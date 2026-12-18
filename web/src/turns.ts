// Turns the server's event stream (app.py) into one pipeline per answer: a row of stages that light up live.

export type Graph = 'router' | 'sql_analyst' | 'etl'
export type Status = 'pending' | 'running' | 'done' | 'warn' | 'error' | 'skipped'
export type Level = 'low' | 'medium' | 'high'

export interface Run { model?: string; text: string; data?: any; dur?: number }
export interface Stage { id: string; graph: Graph; node: string; label: string; status: Status; runs: Run[] }
export interface ApprovalRequest { name: string; args: Record<string, unknown> }
export interface Route { destination: 'sql_analyst' | 'etl' | 'chat'; reason: string }

export interface Turn {
  id: string
  question: string
  stages: Stage[]
  route?: Route
  answer?: string
  error?: string
  approval?: ApprovalRequest[]
  done: boolean
  history?: boolean // restored from memory: answer only, no trace
  total: number
  lastT: number
  offset: number // seconds already spent before a resume (server time restarts at 0)
  llmCalls: number
  fallbacks: number
}

export type ServerEvent =
  | { type: 'token'; graph: Graph; node: string; model?: string; text: string; t: number }
  | { type: 'step'; graph: Graph; node: string; data: any; t: number }
  | { type: 'approval'; requests: ApprovalRequest[] }
  | { type: 'done'; route: Route | null; details: string; answer: string; t: number }
  | { type: 'error'; message: string }

// which llm_pick level each node asks for (see agents/*.py); another model in the stream = a fallback ran
export const LEVEL: Record<string, Level> = {
  'router/classify': 'low', 'router/chat': 'low',
  'sql_analyst/curate_question': 'low', 'sql_analyst/build_context': 'medium', 'sql_analyst/generate_sql': 'high',
  'sql_analyst/judge_result': 'medium', 'sql_analyst/answer_question': 'medium', 'etl/model': 'high',
}
export const PRIMARY: Record<Level, string> = {
  low: 'openai/gpt-oss-20b', medium: 'gemini-3.5-flash-lite', high: 'gemini-3.5-flash',
}
export const AGENT: Record<string, string> = { sql_analyst: 'SQL analyst', etl: 'ETL agent', chat: 'Chat' }

const SQL_STAGES: [string, string][] = [
  ['curate_question', 'Understand'], ['build_context', 'Schema context'], ['generate_sql', 'Write SQL'],
  ['check_safety', 'Safety check'], ['execute_sql', 'Run query'], ['judge_result', 'Judge'], ['answer_question', 'Answer'],
]
const IGNORED = new Set(['router/sql_analyst', 'router/etl', 'router/remember'])

export const isFallback = (stage: Stage, run: Run) => {
  const level = LEVEL[`${stage.graph}/${stage.node}`]
  return !!(level && run.model && run.model !== PRIMARY[level])
}

export function newTurn(question: string): Turn {
  return {
    id: crypto.randomUUID(), question, done: false, total: 0, lastT: 0, offset: 0, llmCalls: 0, fallbacks: 0,
    stages: [{ id: 'route', graph: 'router', node: 'classify', label: 'Route', status: 'pending', runs: [] }],
  }
}

const stage = (graph: Graph, node: string, label: string, status: Status = 'pending'): Stage =>
  ({ id: `${graph}/${node}/${crypto.randomUUID().slice(0, 6)}`, graph, node, label, status, runs: [] })

/** The stage an event belongs to; creates ETL stages on the fly, since a ReAct loop has no fixed shape. */
function stageFor(turn: Turn, graph: Graph, node: string): Stage | undefined {
  if (graph === 'router' && node === 'classify') return turn.stages[0]
  if (graph === 'etl' && node === 'model') {
    const last = turn.stages.at(-1)!
    if (last.node === 'model' && last.status === 'running') return last
    const s = stage('etl', 'model', 'Think'); turn.stages.push(s); return s
  }
  return turn.stages.find((s) => s.graph === graph && s.node === node)
}

function finish(turn: Turn, s: Stage, data: any, t: number) {
  let run = s.status === 'running' ? s.runs.at(-1) : undefined
  if (!run) {
    run = { text: '' }; s.runs.push(run)
    if (LEVEL[`${s.graph}/${s.node}`]) turn.llmCalls++ // structured output streams no tokens
  }
  run.data = data
  run.dur = Math.max(0, t - turn.lastT)
  turn.lastT = t
  if (isFallback(s, run)) turn.fallbacks++
  s.status = 'done'
  if (s.node === 'judge_result' && data.judge_feedback) s.status = 'warn'
  if (s.node === 'check_safety' && data.is_safe === 'No') s.status = 'error'
  if (s.node === 'execute_sql' && String(data.sql_query_result).startsWith('Query failed')) s.status = 'error'
}

export function apply(prev: Turn, ev: ServerEvent): Turn {
  const turn: Turn = structuredClone(prev)
  if (ev.type === 'token') {
    if (IGNORED.has(`${ev.graph}/${ev.node}`) || ev.node.includes('.')) return prev
    const s = stageFor(turn, ev.graph, ev.node)
    if (!s) return prev
    if (s.status !== 'running') {
      if (s.node === 'generate_sql' && s.runs.length) { // a judge-driven retry: the loop starts again
        const i = turn.stages.indexOf(s)
        turn.stages.slice(i + 1).forEach((x) => { if (x.node !== 'answer_question') x.status = 'pending' })
      }
      s.runs.push({ text: '', model: ev.model }); s.status = 'running'; turn.llmCalls++
    }
    const run = s.runs.at(-1)!
    run.text += ev.text
    if (ev.model) run.model = ev.model
    return turn
  }
  if (ev.type === 'step') {
    const t = ev.t + turn.offset
    if (IGNORED.has(`${ev.graph}/${ev.node}`) || ev.node.includes('.')) { turn.lastT = t; return turn }
    if (ev.graph === 'etl' && ev.node === 'tools') {
      for (const m of ev.data.messages ?? []) {
        const s = stage('etl', 'tools', m.name, /^(Failed|Rejected|No such)/.test(m.text) ? 'error' : 'done')
        s.runs.push({ text: '', data: m, dur: Math.max(0, t - turn.lastT) }); turn.stages.push(s)
      }
      turn.lastT = t
      return turn
    }
    const s = stageFor(turn, ev.graph, ev.node)
    if (!s) return turn
    finish(turn, s, ev.data, t)
    if (ev.node === 'classify') {
      turn.route = ev.data.route
      if (turn.route?.destination === 'sql_analyst') turn.stages.push(...SQL_STAGES.map(([n, l]) => stage('sql_analyst', n, l)))
      if (turn.route?.destination === 'chat') turn.stages.push(stage('router', 'chat', 'Reply'))
    }
    if (ev.graph === 'etl' && ev.node === 'model' && !ev.data.messages?.[0]?.tool_calls?.length) s.label = 'Write answer'
    return turn
  }
  if (ev.type === 'approval') {
    const s = stage('etl', 'approval', 'Your approval', 'warn')
    s.runs.push({ text: '', data: ev.requests }); turn.stages.push(s)
    turn.approval = ev.requests
    return turn
  }
  if (ev.type === 'done') {
    turn.answer = ev.answer; turn.done = true; turn.total = ev.t + turn.offset
    if (ev.route) turn.route = ev.route
    for (const s of turn.stages) if (s.status === 'pending' || s.status === 'running') s.status = 'skipped'
    return turn
  }
  turn.error = ev.message; turn.done = true
  for (const s of turn.stages) if (s.status === 'running') s.status = 'error'
  return turn
}

/** Called when the person answers an approval: the stream for the same turn continues. */
export function decide(prev: Turn, decision: 'approve' | 'reject'): Turn {
  const turn: Turn = structuredClone(prev)
  const s = turn.stages.findLast((x) => x.node === 'approval')
  if (s) { s.status = decision === 'approve' ? 'done' : 'error'; s.label = decision === 'approve' ? 'Approved' : 'Rejected' }
  turn.approval = undefined
  turn.offset = turn.lastT
  return turn
}

/** POST to /api/chat and feed each server-sent event to onEvent. */
export async function stream(body: object, onEvent: (ev: ServerEvent) => void) {
  const res = await fetch('/api/chat', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  if (!res.ok || !res.body) throw new Error(`Server error ${res.status}`)
  const reader = res.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    let i
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const line = buf.slice(0, i); buf = buf.slice(i + 2)
      if (line.startsWith('data: ')) onEvent(JSON.parse(line.slice(6)))
    }
  }
}
