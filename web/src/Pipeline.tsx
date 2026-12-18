import { AlertTriangle, Check, ChevronRight, Circle, Loader2, RotateCw, X } from 'lucide-react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { AGENT, LEVEL, isFallback, type Run, type Stage, type Status, type Turn } from './turns'

const STYLE: Record<Status, string> = {
  pending: 'border-dashed border-slate-300 text-slate-400 bg-white',
  running: 'border-indigo-300 text-indigo-700 bg-indigo-50 ring-4 ring-indigo-100',
  done: 'border-emerald-200 text-emerald-800 bg-emerald-50',
  warn: 'border-amber-300 text-amber-800 bg-amber-50',
  error: 'border-rose-300 text-rose-700 bg-rose-50',
  skipped: 'border-dashed border-slate-200 text-slate-300 bg-white line-through',
}

function StatusIcon({ status }: { status: Status }) {
  const c = 'size-3.5 shrink-0'
  if (status === 'running') return <Loader2 className={`${c} animate-spin`} />
  if (status === 'done') return <Check className={c} strokeWidth={2.5} />
  if (status === 'warn') return <AlertTriangle className={c} />
  if (status === 'error') return <X className={c} strokeWidth={2.5} />
  return <Circle className={`${c} opacity-50`} />
}

export function PipelineStrip({ turn, selected, onSelect }: {
  turn: Turn; selected?: string; onSelect: (s: Stage) => void
}) {
  return (
    <ol className="flex flex-wrap items-center gap-y-2" aria-label="Agent pipeline">
      {turn.stages.map((s, i) => (
        <li key={s.id} className="flex items-center">
          {i > 0 && <ChevronRight className="mx-1 size-3.5 text-slate-300" aria-hidden />}
          <button
            onClick={() => onSelect(s)}
            disabled={s.status === 'pending' || s.status === 'skipped'}
            className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition
              hover:shadow-sm disabled:cursor-default disabled:hover:shadow-none
              ${STYLE[s.status]} ${selected === s.id ? 'outline-2 outline-offset-2 outline-indigo-500' : ''}`}
          >
            <StatusIcon status={s.status} />
            {s.label}
            {s.runs.length > 1 && (
              <span className="flex items-center gap-0.5 rounded-full bg-white/70 px-1 text-[10px]">
                <RotateCw className="size-2.5" />{s.runs.length}
              </span>
            )}
          </button>
        </li>
      ))}
    </ol>
  )
}

/** One line under the strip while a model is writing: which step, which model, the latest words. */
export function LiveLine({ turn }: { turn: Turn }) {
  const s = turn.stages.find((x) => x.status === 'running')
  const run = s?.runs.at(-1)
  if (!s || !run) return null
  return (
    <div className="mt-3 flex items-center gap-2 overflow-hidden text-xs text-slate-500">
      <span className="shrink-0 font-medium text-indigo-600">{s.label}</span>
      {run.model && <span className="shrink-0 font-mono text-slate-400">{run.model}</span>}
      <span className="truncate font-mono text-slate-400">{run.text.length > 120 ? '…' : ''}{run.text.slice(-120).replace(/\s+/g, ' ')}</span>
    </div>
  )
}

function ResultTable({ text }: { text: string }) {
  const lines = text.split('\n')
  if (lines.length < 2) return <p className="text-sm text-slate-500">No rows.</p>
  return (
    <div className="max-h-72 overflow-auto rounded-lg border border-slate-200">
      <table className="w-full text-left font-mono text-xs">
        <thead className="sticky top-0 bg-slate-50">
          <tr>{lines[0].split(' | ').map((h, i) => <th key={i} className="border-b border-slate-200 px-3 py-1.5 font-semibold">{h}</th>)}</tr>
        </thead>
        <tbody>
          {lines.slice(1, 101).map((l, r) => (
            <tr key={r} className="odd:bg-white even:bg-slate-50/60">
              {l.split(' | ').map((c, i) => <td key={i} className="px-3 py-1 whitespace-nowrap">{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const Code = ({ children }: { children: string }) => (
  <pre className="max-h-80 overflow-auto rounded-lg bg-slate-900 p-3 font-mono text-xs leading-relaxed text-slate-100 whitespace-pre-wrap">{children}</pre>
)

function RunBody({ stage, run }: { stage: Stage; run: Run }) {
  const d = run.data
  if (!d) return run.text ? <Code>{run.text}</Code> : <p className="text-sm text-slate-400">Working…</p>
  switch (stage.node) {
    case 'classify':
      return <p className="text-sm">Sent to <b>{AGENT[d.route.destination]}</b>. <span className="text-slate-500">{d.route.reason}</span></p>
    case 'curate_question':
      return <blockquote className="border-l-2 border-indigo-200 pl-3 text-sm">{d.curated_ques}</blockquote>
    case 'build_context':
      return <Code>{d.prompt_query_context}</Code>
    case 'generate_sql':
      return <Code>{d.generated_sql_query}</Code>
    case 'check_safety':
      return d.is_safe === 'Yes'
        ? <p className="text-sm text-emerald-700">Read-only SELECT. Allowed to run.</p>
        : <p className="text-sm text-rose-700">Blocked: not a single read-only SELECT. Nothing was run.</p>
    case 'execute_sql':
      return String(d.sql_query_result).startsWith('Query failed')
        ? <Code>{d.sql_query_result}</Code> : <ResultTable text={d.sql_query_result} />
    case 'judge_result':
      return d.judge_feedback
        ? <div className="text-sm"><p className="font-medium text-amber-800">Rejected. Feedback sent back to Write SQL:</p><p className="mt-1">{d.judge_feedback}</p></div>
        : <p className="text-sm text-emerald-700">The query and its result answer the question.</p>
    case 'model': {
      const m = d.messages?.[0]
      if (!m) return null
      return (
        <div className="space-y-2 text-sm">
          {m.tool_calls.map((c: any, i: number) => (
            <div key={i}><span className="text-slate-500">Calls </span><code className="font-semibold">{c.name}</code><Code>{JSON.stringify(c.args, null, 2)}</Code></div>
          ))}
          {m.text && <div className="prose-sm"><Markdown remarkPlugins={[remarkGfm]}>{m.text}</Markdown></div>}
        </div>
      )
    }
    case 'tools':
      return <Code>{d.text}</Code>
    case 'approval':
      return <Code>{d.map((r: any) => `${r.name}(${JSON.stringify(r.args)})`).join('\n')}</Code>
    default:
      return <div className="text-sm"><Markdown remarkPlugins={[remarkGfm]}>{d.final_answer ?? run.text}</Markdown></div>
  }
}

const EXPLAIN: Record<string, string> = {
  classify: 'A small, fast model reads the request and picks the agent, returning a Pydantic-validated Route.',
  curate_question: 'Rewrites the question so it stands alone, using the last turns of memory for follow-ups.',
  build_context: 'Context engineering: the live schema, keys and category values, plus a focused brief for the SQL writer.',
  generate_sql: 'The strongest model writes the SQL. On a retry it also sees the rejected query and the judge’s feedback.',
  check_safety: 'Code, not an LLM: only a single read-only SELECT may run. The DB transaction is read-only too.',
  execute_sql: 'Runs in a read-only transaction with a 15s timeout, returning at most 100 rows.',
  judge_result: 'LLM as a judge: a second model checks the query and its result. A rejection loops back to Write SQL (max 3 tries).',
  answer_question: 'Writes the answer from the result rows only.',
  model: 'ReAct: the agent reasons, then picks the next tool, or answers.',
  tools: 'A tool ran: its output goes back to the agent.',
  approval: 'Human in the loop: the agent paused before a destructive tool. Its state is saved in Postgres.',
  chat: 'No data needed: a small model replies directly.',
}

export function StageDrawer({ stage, onClose }: { stage: Stage; onClose: () => void }) {
  const level = LEVEL[`${stage.graph}/${stage.node}`]
  return (
    <aside className="drawer-in fixed inset-y-0 right-0 z-30 flex w-full max-w-lg flex-col border-l border-slate-200 bg-white shadow-2xl" aria-label="Step details">
      <header className="flex items-start justify-between gap-4 border-b border-slate-100 px-6 py-5">
        <div>
          <p className="text-xs font-medium tracking-wide text-slate-400 uppercase">{stage.graph === 'router' ? 'Router' : AGENT[stage.graph]} · {stage.node}</p>
          <h2 className="mt-1 text-lg font-semibold text-slate-900">{stage.label}</h2>
          <p className="mt-1 text-sm text-slate-500">{EXPLAIN[stage.node]}</p>
        </div>
        <button onClick={onClose} className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700" aria-label="Close">
          <X className="size-5" />
        </button>
      </header>
      <div className="flex-1 space-y-5 overflow-y-auto px-6 py-5">
        {stage.runs.map((run, i) => (
          <section key={i}>
            <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
              {stage.runs.length > 1 && <span className="font-semibold text-slate-700">Attempt {i + 1}</span>}
              {level && <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">{level} tier</span>}
              {run.model && <span className="font-mono text-slate-500">{run.model}</span>}
              {isFallback(stage, run) && <span className="rounded-md bg-rose-50 px-1.5 py-0.5 font-medium text-rose-700">fallback</span>}
              {run.dur != null && <span className="ml-auto font-mono text-slate-400">{run.dur.toFixed(2)}s</span>}
            </div>
            <RunBody stage={stage} run={run} />
          </section>
        ))}
      </div>
    </aside>
  )
}
