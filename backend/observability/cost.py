"""Token cost estimation, per-run aggregation and budget enforcement.

Prices are expressed in USD per million tokens and supplied by the caller through a
:class:`PriceTable`. The module ships without built-in prices on purpose: pricing
changes, so a deployment should load its own table (see :meth:`PriceTable.from_dict`).

Money is computed with :class:`decimal.Decimal` to avoid binary floating-point
drift when many small charges are summed.
"""

import json
import logging
import math
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TOKENS_PER_UNIT = Decimal(1_000_000)
_MONEY_QUANTUM = Decimal("0.000001")
_PRICE_FIELDS = (
    "input_per_mtok",
    "output_per_mtok",
    "cache_read_per_mtok",
    "cache_write_per_mtok",
)
_USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


class CostError(ValueError):
    """Raised for invalid prices, token counts or budget configuration."""


class UnknownModelError(CostError):
    """Raised when no price is configured for a model."""


class BudgetExceededError(RuntimeError):
    """Raised by :meth:`CostLedger.enforce` when a run is over budget."""


def _to_decimal(value: Any, what: str) -> Decimal:
    if isinstance(value, bool):
        raise CostError(f"{what} must be a number, not a boolean")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, (int, str)):
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise CostError(f"{what} is not a valid number: {value!r}") from exc
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise CostError(f"{what} must be finite")
        number = Decimal(str(value))
    else:
        raise CostError(f"{what} must be a number, got {type(value).__name__}")
    if not number.is_finite():
        raise CostError(f"{what} must be finite")
    return number


def _check_non_negative_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CostError(f"{what} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise CostError(f"{what} must not be negative, got {value}")
    return value


@dataclass(frozen=True)
class ModelPrice:
    """Price of one model in USD per million tokens.

    Cache prices are optional. When omitted, cached tokens are charged at the
    plain input price, which is the conservative choice for budgeting.
    """

    model: str
    input_per_mtok: Decimal
    output_per_mtok: Decimal
    cache_read_per_mtok: Decimal | None = None
    cache_write_per_mtok: Decimal | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise CostError("model name must be a non-empty string")
        for name in ("input_per_mtok", "output_per_mtok"):
            value = _to_decimal(getattr(self, name), f"{self.model}.{name}")
            if value < 0:
                raise CostError(f"{self.model}.{name} must not be negative")
            object.__setattr__(self, name, value)
        for name in ("cache_read_per_mtok", "cache_write_per_mtok"):
            raw = getattr(self, name)
            if raw is None:
                continue
            value = _to_decimal(raw, f"{self.model}.{name}")
            if value < 0:
                raise CostError(f"{self.model}.{name} must not be negative")
            object.__setattr__(self, name, value)

    @property
    def effective_cache_read(self) -> Decimal:
        """Rate applied to cache-read tokens."""
        return self.input_per_mtok if self.cache_read_per_mtok is None else self.cache_read_per_mtok

    @property
    def effective_cache_write(self) -> Decimal:
        """Rate applied to cache-write tokens."""
        return self.input_per_mtok if self.cache_write_per_mtok is None else self.cache_write_per_mtok


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for one or more model calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __post_init__(self) -> None:
        for name in _USAGE_FIELDS:
            _check_non_negative_int(getattr(self, name), name)

    @property
    def total_tokens(self) -> int:
        """Sum of every token category."""
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens

    def __add__(self, other: object) -> "TokenUsage":
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "TokenUsage":
        """Build usage from a mapping, rejecting unknown keys so typos are visible."""
        unknown = sorted(set(data) - set(_USAGE_FIELDS))
        if unknown:
            raise CostError(f"unknown token usage field(s): {', '.join(unknown)}")
        return cls(**{key: data[key] for key in _USAGE_FIELDS if key in data})


@dataclass(frozen=True)
class CostBreakdown:
    """Cost of one usage record, split by token category."""

    model: str
    input_usd: Decimal
    output_usd: Decimal
    cache_read_usd: Decimal
    cache_write_usd: Decimal

    @property
    def total_usd(self) -> Decimal:
        """Sum of all categories."""
        return self.input_usd + self.output_usd + self.cache_read_usd + self.cache_write_usd

    def as_dict(self) -> dict[str, str]:
        """Money values as fixed six-decimal strings, safe for JSON."""

        def fmt(value: Decimal) -> str:
            return str(value.quantize(_MONEY_QUANTUM))

        return {
            "model": self.model,
            "input_usd": fmt(self.input_usd),
            "output_usd": fmt(self.output_usd),
            "cache_read_usd": fmt(self.cache_read_usd),
            "cache_write_usd": fmt(self.cache_write_usd),
            "total_usd": fmt(self.total_usd),
        }


class PriceTable:
    """Collection of :class:`ModelPrice` entries keyed by model name."""

    def __init__(self, prices: Iterable[ModelPrice] = ()) -> None:
        self._prices: dict[str, ModelPrice] = {}
        for price in prices:
            self.add(price)

    def add(self, price: ModelPrice) -> None:
        """Register a price. Duplicate model names are rejected."""
        if price.model in self._prices:
            raise CostError(f"duplicate price entry for model {price.model!r}")
        self._prices[price.model] = price

    def get(self, model: str) -> ModelPrice:
        """Return the price for ``model`` or raise :class:`UnknownModelError`."""
        try:
            return self._prices[model]
        except KeyError:
            known = ", ".join(sorted(self._prices)) or "none configured"
            raise UnknownModelError(f"no price configured for model {model!r} (known: {known})") from None

    def models(self) -> list[str]:
        """Sorted model names in the table."""
        return sorted(self._prices)

    def __contains__(self, model: object) -> bool:
        return model in self._prices

    def __len__(self) -> int:
        return len(self._prices)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PriceTable":
        """Build a table from ``{"models": {name: {input_per_mtok: ..., ...}}}``."""
        if not isinstance(data, Mapping) or set(data) != {"models"}:
            raise CostError('price table must be an object with exactly one key: "models"')
        models = data["models"]
        if not isinstance(models, Mapping) or not models:
            raise CostError('"models" must be a non-empty object of model prices')
        table = cls()
        for model, entry in models.items():
            if not isinstance(entry, Mapping):
                raise CostError(f"price entry for {model!r} must be an object")
            unknown = sorted(set(entry) - set(_PRICE_FIELDS))
            if unknown:
                raise CostError(f"unknown price field(s) for {model!r}: {', '.join(unknown)}")
            missing = [name for name in ("input_per_mtok", "output_per_mtok") if name not in entry]
            if missing:
                raise CostError(f"price entry for {model!r} is missing: {', '.join(missing)}")
            table.add(ModelPrice(model=model, **{key: entry[key] for key in entry}))
        return table

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PriceTable":
        """Load a price table from a JSON file."""
        source = Path(path)
        if not source.is_file():
            raise CostError(f"price table not found: {source}")
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CostError(f"price table {source} is not valid JSON: {exc.msg} (line {exc.lineno})") from exc
        return cls.from_dict(data)


def estimate_cost(model: str, usage: TokenUsage, table: PriceTable) -> CostBreakdown:
    """Price one usage record. Rates are per million tokens."""
    price = table.get(model)

    def charge(tokens: int, rate: Decimal) -> Decimal:
        return Decimal(tokens) * rate / TOKENS_PER_UNIT

    return CostBreakdown(
        model=model,
        input_usd=charge(usage.input_tokens, price.input_per_mtok),
        output_usd=charge(usage.output_tokens, price.output_per_mtok),
        cache_read_usd=charge(usage.cache_read_tokens, price.effective_cache_read),
        cache_write_usd=charge(usage.cache_write_tokens, price.effective_cache_write),
    )


@dataclass(frozen=True)
class BudgetPolicy:
    """Spending limits in USD. ``None`` means the limit is not enforced."""

    max_usd_per_run: Decimal | None = None
    max_usd_total: Decimal | None = None

    def __post_init__(self) -> None:
        for name in ("max_usd_per_run", "max_usd_total"):
            raw = getattr(self, name)
            if raw is None:
                continue
            value = _to_decimal(raw, name)
            if value < 0:
                raise CostError(f"{name} must not be negative")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class BudgetStatus:
    """Result of comparing spend against a limit.

    ``exceeded`` is strictly greater-than: spending exactly the limit is allowed.
    """

    scope: str
    spent_usd: Decimal
    limit_usd: Decimal | None
    exceeded: bool

    @property
    def remaining_usd(self) -> Decimal | None:
        """Headroom left under the limit, clamped at zero; ``None`` without a limit."""
        if self.limit_usd is None:
            return None
        return max(Decimal(0), self.limit_usd - self.spent_usd)


@dataclass
class RunCost:
    """Accumulated spend for one run."""

    run_id: str
    calls: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: Decimal = Decimal(0)
    by_model: dict[str, Decimal] = field(default_factory=dict)


class CostLedger:
    """Thread-safe accumulator of model-call costs grouped by run."""

    def __init__(self, table: PriceTable, policy: BudgetPolicy | None = None) -> None:
        self._table = table
        self._policy = policy or BudgetPolicy()
        self._lock = threading.Lock()
        self._runs: dict[str, RunCost] = {}

    @property
    def policy(self) -> BudgetPolicy:
        """Budget limits applied by this ledger."""
        return self._policy

    def record(self, run_id: str, model: str, usage: TokenUsage) -> CostBreakdown:
        """Price a model call and add it to the run's totals."""
        if not isinstance(run_id, str) or not run_id:
            raise CostError("run_id must be a non-empty string")
        breakdown = estimate_cost(model, usage, self._table)
        with self._lock:
            entry = self._runs.setdefault(run_id, RunCost(run_id=run_id))
            entry.calls += 1
            entry.usage = entry.usage + usage
            entry.cost_usd += breakdown.total_usd
            entry.by_model[model] = entry.by_model.get(model, Decimal(0)) + breakdown.total_usd
        return breakdown

    def run_total(self, run_id: str) -> Decimal:
        """Total USD spent by one run; zero for unknown runs."""
        with self._lock:
            entry = self._runs.get(run_id)
            return entry.cost_usd if entry else Decimal(0)

    def run_cost(self, run_id: str) -> RunCost | None:
        """Copy of the accumulated record for one run, or ``None``."""
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return None
            return RunCost(
                run_id=entry.run_id,
                calls=entry.calls,
                usage=entry.usage,
                cost_usd=entry.cost_usd,
                by_model=dict(entry.by_model),
            )

    def runs(self) -> list[str]:
        """Run identifiers seen so far, sorted."""
        with self._lock:
            return sorted(self._runs)

    def grand_total(self) -> Decimal:
        """USD spent across all runs."""
        with self._lock:
            return sum((entry.cost_usd for entry in self._runs.values()), Decimal(0))

    def check_budget(self, run_id: str) -> BudgetStatus:
        """Compare the run's spend and the overall spend against the policy.

        The per-run limit is checked first; the total limit is reported when the
        per-run limit is not exceeded.
        """
        run_spent = self.run_total(run_id)
        if self._policy.max_usd_per_run is not None and run_spent > self._policy.max_usd_per_run:
            return BudgetStatus("run", run_spent, self._policy.max_usd_per_run, True)
        total = self.grand_total()
        if self._policy.max_usd_total is not None and total > self._policy.max_usd_total:
            return BudgetStatus("total", total, self._policy.max_usd_total, True)
        if self._policy.max_usd_per_run is not None:
            return BudgetStatus("run", run_spent, self._policy.max_usd_per_run, False)
        return BudgetStatus("total", total, self._policy.max_usd_total, False)

    def can_afford(self, run_id: str, model: str, usage: TokenUsage) -> bool:
        """Predict whether a call would keep the run and total within budget.

        The call is priced but not recorded. Use this before issuing a request.
        """
        projected = estimate_cost(model, usage, self._table).total_usd
        if self._policy.max_usd_per_run is not None:
            if self.run_total(run_id) + projected > self._policy.max_usd_per_run:
                return False
        if self._policy.max_usd_total is not None:
            if self.grand_total() + projected > self._policy.max_usd_total:
                return False
        return True

    def enforce(self, run_id: str) -> None:
        """Raise :class:`BudgetExceededError` if the run or the total is over budget."""
        status = self.check_budget(run_id)
        if status.exceeded:
            raise BudgetExceededError(
                f"{status.scope} budget exceeded for run {run_id!r}: "
                f"spent {status.spent_usd} USD, limit {status.limit_usd} USD"
            )
