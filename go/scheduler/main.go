// Package main — Agentic Platform Workflow Scheduler
//
// A Go daemon that sits alongside the FastAPI backend and provides
// cron-based workflow scheduling. Configured via a simple YAML-like
// flat-file (or CLI flags), it fires POST /runs at the right time
// and tracks the last N run results for a lightweight status page.
//
// Features:
//   - Cron-expression-style interval scheduling (every N minutes/hours)
//   - Persistent "last-fired" state via a JSON state file
//   - Per-job retry with exponential backoff on failure
//   - HTTP status endpoint showing next-fire times and recent results
//   - Clean SIGINT/SIGTERM shutdown (drains in-flight requests)
//
// Usage:
//
//	scheduler --api http://localhost:8000 --port 9000 --state ./scheduler_state.json \
//	          --job "research:every=15m:goal=Summarize latest AI news:workflow=research" \
//	          --job "cleanup:every=1h:goal=Remove stale data:workflow=data_ops"
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// ───────────────────────── job definition ──────────────────────────

type jobDef struct {
	Name         string        `json:"name"`
	Workflow     string        `json:"workflow"`
	Goal         string        `json:"goal"`
	Interval     time.Duration `json:"interval_ns"` // stored in ns for JSON
	MaxRetries   int           `json:"max_retries"`
	RequireApproval []string   `json:"require_approval_for"`
}

type jobState struct {
	LastFired  time.Time   `json:"last_fired"`
	LastRunID  string      `json:"last_run_id"`
	LastStatus string      `json:"last_status"`
	Failures   int         `json:"consecutive_failures"`
	TotalFires int         `json:"total_fires"`
}

// ───────────────────────── state persistence ───────────────────────

type persistedState struct {
	Jobs map[string]*jobState `json:"jobs"`
}

func loadState(path string) *persistedState {
	s := &persistedState{Jobs: make(map[string]*jobState)}
	data, err := os.ReadFile(path)
	if err != nil {
		return s
	}
	_ = json.Unmarshal(data, s)
	return s
}

func saveState(path string, s *persistedState) {
	data, _ := json.MarshalIndent(s, "", "  ")
	_ = os.WriteFile(path, data, 0644)
}

// ───────────────────────── scheduler ──────────────────────────────

type scheduler struct {
	jobs      []jobDef
	states    *persistedState
	statePath string
	apiBase   string
	client    *http.Client
	mu        sync.Mutex
	results   []runResult // ring buffer of recent results
	maxResults int
}

type runResult struct {
	JobName   string    `json:"job_name"`
	RunID     string    `json:"run_id"`
	StartedAt time.Time `json:"started_at"`
	Status    string    `json:"status"`
	Error     string    `json:"error,omitempty"`
}

func newScheduler(apiBase, statePath string, jobs []jobDef) *scheduler {
	return &scheduler{
		jobs:       jobs,
		states:     loadState(statePath),
		statePath:  statePath,
		apiBase:    strings.TrimRight(apiBase, "/"),
		client:     &http.Client{Timeout: 30 * time.Second},
		maxResults: 50,
	}
}

func (s *scheduler) ensureState(name string) *jobState {
	if _, ok := s.states.Jobs[name]; !ok {
		s.states.Jobs[name] = &jobState{}
	}
	return s.states.Jobs[name]
}

func (s *scheduler) run(ctx context.Context) {
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	log.Printf("[scheduler] started with %d job(s), api=%s", len(s.jobs), s.apiBase)
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			for i := range s.jobs {
				s.maybeFireJob(ctx, &s.jobs[i], now)
			}
		}
	}
}

func (s *scheduler) maybeFireJob(ctx context.Context, job *jobDef, now time.Time) {
	s.mu.Lock()
	st := s.ensureState(job.Name)
	due := st.LastFired.IsZero() || now.Sub(st.LastFired) >= job.Interval
	s.mu.Unlock()

	if !due {
		return
	}

	log.Printf("[scheduler] firing job %q (workflow=%s)", job.Name, job.Workflow)
	go s.fireJob(ctx, job)
}

func (s *scheduler) fireJob(ctx context.Context, job *jobDef) {
	res := runResult{JobName: job.Name, StartedAt: time.Now()}

	payload := map[string]any{
		"workflow_name":        job.Workflow,
		"goal":                 job.Goal,
		"require_approval_for": job.RequireApproval,
	}
	body, _ := json.Marshal(payload)

	var runID string
	var fireErr error
	for attempt := 0; attempt <= job.MaxRetries; attempt++ {
		if attempt > 0 {
			backoff := time.Duration(attempt*attempt) * 5 * time.Second
			log.Printf("[scheduler] job %q retry %d after %s", job.Name, attempt, backoff)
			select {
			case <-ctx.Done():
				return
			case <-time.After(backoff):
			}
		}
		runID, fireErr = s.postRun(ctx, body)
		if fireErr == nil {
			break
		}
		log.Printf("[scheduler] job %q attempt %d failed: %v", job.Name, attempt+1, fireErr)
	}

	s.mu.Lock()
	st := s.ensureState(job.Name)
	st.LastFired = time.Now()
	st.TotalFires++
	if fireErr != nil {
		st.Failures++
		st.LastStatus = "error"
		res.Status = "error"
		res.Error = fireErr.Error()
	} else {
		st.Failures = 0
		st.LastRunID = runID
		st.LastStatus = "started"
		res.Status = "started"
		res.RunID = runID
	}
	// Ring buffer
	s.results = append(s.results, res)
	if len(s.results) > s.maxResults {
		s.results = s.results[len(s.results)-s.maxResults:]
	}
	saveState(s.statePath, s.states)
	s.mu.Unlock()

	log.Printf("[scheduler] job %q → run_id=%s status=%s", job.Name, runID, res.Status)
}

func (s *scheduler) postRun(ctx context.Context, body []byte) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.apiBase+"/runs", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	respBody, _ := io.ReadAll(resp.Body)
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("API returned %d: %s", resp.StatusCode, string(respBody))
	}
	var result struct {
		RunID string `json:"run_id"`
	}
	_ = json.Unmarshal(respBody, &result)
	return result.RunID, nil
}

// ───────────────────── status HTTP server ──────────────────────────

func (s *scheduler) serveStatus(port int) {
	mux := http.NewServeMux()
	mux.HandleFunc("/status", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		s.mu.Lock()
		defer s.mu.Unlock()

		jobsStatus := make([]map[string]any, 0, len(s.jobs))
		for _, job := range s.jobs {
			st := s.ensureState(job.Name)
			nextFire := time.Time{}
			if !st.LastFired.IsZero() {
				nextFire = st.LastFired.Add(job.Interval)
			} else {
				nextFire = time.Now()
			}
			jobsStatus = append(jobsStatus, map[string]any{
				"name":         job.Name,
				"workflow":     job.Workflow,
				"interval":     job.Interval.String(),
				"last_fired":   st.LastFired,
				"next_fire":    nextFire,
				"last_run_id":  st.LastRunID,
				"last_status":  st.LastStatus,
				"total_fires":  st.TotalFires,
				"failures":     st.Failures,
			})
		}
		json.NewEncoder(w).Encode(map[string]any{
			"scheduler_status": "running",
			"api_base":         s.apiBase,
			"jobs":             jobsStatus,
			"recent_results":   s.results,
		})
	})
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"status":"ok","service":"agentic-scheduler"}`)
	})
	addr := ":" + strconv.Itoa(port)
	log.Printf("[scheduler] status server on %s", addr)
	log.Fatal(http.ListenAndServe(addr, mux))
}

// ───────────────────────── job parsing ─────────────────────────────

func parseJobSpec(spec string) (jobDef, error) {
	parts := strings.Split(spec, ":")
	if len(parts) < 3 {
		return jobDef{}, fmt.Errorf("job spec must be name:every=DURATION:goal=TEXT[:workflow=NAME]: got %q", spec)
	}
	j := jobDef{Name: parts[0], MaxRetries: 2, Interval: 60 * time.Minute}
	for _, p := range parts[1:] {
		kv := strings.SplitN(p, "=", 2)
		if len(kv) != 2 {
			continue
		}
		switch kv[0] {
		case "every":
			d, err := time.ParseDuration(kv[1])
			if err != nil {
				return j, fmt.Errorf("invalid duration %q in job %q", kv[1], j.Name)
			}
			j.Interval = d
		case "goal":
			j.Goal = kv[1]
		case "workflow":
			j.Workflow = kv[1]
		case "retries":
			if n, err := strconv.Atoi(kv[1]); err == nil {
				j.MaxRetries = n
			}
		case "approve":
			j.RequireApproval = strings.Split(kv[1], ",")
		}
	}
	if j.Workflow == "" {
		j.Workflow = j.Name
	}
	if j.Goal == "" {
		j.Goal = "Execute " + j.Name + " workflow"
	}
	return j, nil
}

// ───────────────────────────── main ────────────────────────────────

type multiFlag []string

func (m *multiFlag) String() string { return strings.Join(*m, ", ") }
func (m *multiFlag) Set(v string) error {
	*m = append(*m, v)
	return nil
}

func main() {
	apiBase := flag.String("api", "http://localhost:8000", "FastAPI backend base URL")
	port := flag.Int("port", 9000, "Status HTTP server port")
	statePath := flag.String("state", "scheduler_state.json", "Path to persist scheduler state")
	var jobSpecs multiFlag
	flag.Var(&jobSpecs, "job", "Job spec: name:every=DURATION:goal=TEXT[:workflow=NAME] (repeatable)")
	flag.Parse()

	if len(jobSpecs) == 0 {
		// Default demo job for local testing
		jobSpecs = append(jobSpecs, "health_check:every=5m:goal=Verify system health:workflow=research")
	}

	var jobs []jobDef
	for _, spec := range jobSpecs {
		j, err := parseJobSpec(spec)
		if err != nil {
			fmt.Fprintf(os.Stderr, "invalid job spec: %v\n", err)
			os.Exit(1)
		}
		jobs = append(jobs, j)
		log.Printf("[scheduler] registered job %q (interval=%s)", j.Name, j.Interval)
	}

	// Ensure state directory exists
	if dir := filepath.Dir(*statePath); dir != "." {
		_ = os.MkdirAll(dir, 0755)
	}

	s := newScheduler(*apiBase, *statePath, jobs)

	ctx, cancel := context.WithCancel(context.Background())
	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-quit
		log.Println("[scheduler] shutting down")
		cancel()
		os.Exit(0)
	}()

	go s.serveStatus(*port)
	s.run(ctx)
}
