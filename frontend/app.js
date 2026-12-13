const API = '';
let selectedRunId = null;
let pollInterval = null;

async function loadHealth() {
  try {
    const r = await fetch(`${API}/health`);
    const d = await r.json();
    const grid = document.getElementById('featuresGrid');
    const f = d.features;
    grid.innerHTML = [
      ['Anthropic Agent', f.anthropic_agent],
      ['Tool Calling', f.tool_calling],
      ['Human Approval', f.human_approval],
      ['Local Mode', f.local_mode],
    ].map(([k, v]) => `<div class="feat-row"><span>${k}</span><span class="${v ? 'on' : 'off'}">${v ? '✓ Active' : '○ Inactive'}</span></div>`).join('');
  } catch {}
}

async function loadTools() {
  try {
    const r = await fetch(`${API}/tools`);
    const tools = await r.json();
    document.getElementById('toolsGrid').innerHTML = tools.map(t =>
      `<div class="tool-card"><div class="tool-name">⚙ ${t.name}</div><div class="tool-desc">${t.description}</div><span class="approval-badge ${t.requires_approval ? 'approval-yes' : 'approval-no'}">${t.requires_approval ? '⚠ Needs approval' : '✓ Auto'}</span></div>`
    ).join('');
  } catch {}
}

async function loadRuns() {
  try {
    const r = await fetch(`${API}/runs`);
    const runs = await r.json();
    const container = document.getElementById('runList');
    if (!runs.length) { container.innerHTML = '<div class="empty">No runs yet. Start one above.</div>'; return; }
    container.innerHTML = runs.map(run =>
      `<div class="run-item${run.run_id === selectedRunId ? ' active' : ''}" onclick="selectRun('${run.run_id}')">
        <div class="run-header">
          <span class="run-name">${run.workflow_name}</span>
          <span class="status-badge status-${run.status}">${run.status}</span>
        </div>
        <div class="run-goal">${run.goal}</div>
        <div style="font-size:0.7rem;color:var(--muted);margin-top:0.3rem">${run.steps.length} step${run.steps.length !== 1 ? 's' : ''} · ${run.created_at ? new Date(run.created_at).toLocaleTimeString() : ''}</div>
      </div>`
    ).join('');
    if (selectedRunId) { const sel = runs.find(r => r.run_id === selectedRunId); if (sel) renderDetail(sel); }
  } catch {}
}

async function startRun() {
  const name = document.getElementById('wfName').value.trim();
  const goal = document.getElementById('wfGoal').value.trim();
  if (!goal) { showStartError('Please enter a goal.'); return; }
  const approval = [...document.querySelectorAll('[id^="ap-"]:checked')].map(cb => cb.value);
  try {
    const r = await fetch(`${API}/runs`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workflow_name: name || 'Agent Run', goal, require_approval_for: approval }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail);
    document.getElementById('startError').style.display = 'none';
    await loadRuns();
    selectRun(d.run_id);
    startPolling();
  } catch (e) { showStartError(e.message); }
}

function showStartError(msg) {
  const el = document.getElementById('startError');
  el.textContent = msg; el.style.display = '';
}

function selectRun(id) {
  selectedRunId = id;
  document.querySelectorAll('.run-item').forEach(el => el.classList.toggle('active', el.onclick?.toString().includes(id)));
  loadRunDetail(id);
  startPolling();
}

async function loadRunDetail(id) {
  try {
    const r = await fetch(`${API}/runs/${id}`);
    if (!r.ok) return;
    renderDetail(await r.json());
  } catch {}
}

function renderDetail(run) {
  document.getElementById('detailCard').style.display = '';
  document.getElementById('detailTitle').textContent = run.workflow_name;
  document.getElementById('detailStatus').textContent = run.status;
  document.getElementById('detailStatus').className = `status-badge status-${run.status}`;
  document.getElementById('detailGoal').textContent = run.goal;

  const stepsList = document.getElementById('stepsList');
  if (!run.steps.length) {
    stepsList.innerHTML = '<div style="color:var(--muted);font-size:0.8rem;padding:0.5rem">Agent is thinking...</div>';
  } else {
    stepsList.innerHTML = run.steps.map(step => {
      const outputStr = step.tool_output ? JSON.stringify(step.tool_output, null, 2).slice(0, 300) : '';
      const approvalActions = step.status === 'awaiting_approval'
        ? `<div class="approval-actions">
            <button class="btn btn-sm btn-green" onclick="approveStep('${run.run_id}', '${step.step_id}', true)">Approve</button>
            <button class="btn btn-sm btn-red" onclick="approveStep('${run.run_id}', '${step.step_id}', false)">Reject</button>
          </div>`
        : '';
      return `<div class="step-item ${step.status}">
        <div class="step-header">
          <span class="step-tool">⚙ ${step.tool_name}</span>
          <span class="status-badge status-${step.status}">${step.status}</span>
        </div>
        <div class="step-input">Input: ${JSON.stringify(step.tool_input)}</div>
        ${outputStr ? `<div class="step-output">↳ ${outputStr}${step.tool_output && JSON.stringify(step.tool_output).length > 300 ? '...' : ''}</div>` : ''}
        ${approvalActions}
      </div>`;
    }).join('');
  }

  const answerBox = document.getElementById('answerBox');
  if (run.final_answer) {
    document.getElementById('answerText').textContent = run.final_answer;
    answerBox.style.display = '';
  } else {
    answerBox.style.display = 'none';
  }
}

async function approveStep(runId, stepId, approved) {
  try {
    await fetch(`${API}/runs/${runId}/steps/${stepId}/approve`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ approved }),
    });
    await loadRunDetail(runId);
    await loadRuns();
  } catch {}
}

function startPolling() {
  if (pollInterval) clearInterval(pollInterval);
  pollInterval = setInterval(async () => {
    await loadRuns();
    if (selectedRunId) {
      const r = await fetch(`${API}/runs/${selectedRunId}`).then(r => r.json()).catch(() => null);
      if (r) {
        renderDetail(r);
        if (['completed', 'failed', 'cancelled'].includes(r.status)) {
          clearInterval(pollInterval);
          pollInterval = null;
        }
      }
    }
  }, 2000);
}

loadHealth();
loadTools();
loadRuns();
