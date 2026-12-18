import { ArrowUp, Database, FileSpreadsheet, MessageSquare, Plus, ShieldCheck, Sparkles, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { LiveLine, PipelineStrip, StageDrawer } from './Pipeline'
import { AGENT, apply, decide, newTurn, stream, type ServerEvent, type Stage, type Turn } from './turns'

interface Thread { id: string; title: string }
const newId = () => crypto.randomUUID().slice(0, 8)
const loadThreads = (): Thread[] => JSON.parse(localStorage.getItem('parallax.threads') ?? '[]')

const EXAMPLES = [
  { icon: Database, agent: 'SQL analyst', q: 'Which city has the most completed rides?' },
  { icon: Database, agent: 'SQL analyst', q: 'Top 5 drivers by average rating, with their vehicle type' },
  { icon: Sparkles, agent: 'Follow-up', q: 'And only for bikes?' },
  { icon: FileSpreadsheet, agent: 'ETL agent', q: 'Which CSV files are there, and which are loaded?' },
  { icon: FileSpreadsheet, agent: 'ETL agent', q: 'Create a view called user_spend with each user’s total paid amount' },
  { icon: ShieldCheck, agent: 'Human in the loop', q: 'Drop the user_spend view' },
]

function Answer({ text }: { text: string }) {
  return (
    <div className="prose-answer text-[15px] leading-relaxed text-slate-800">
      <Markdown remarkPlugins={[remarkGfm]}>{text}</Markdown>
    </div>
  )
}

export default function Chat() {
  const [threads, setThreads] = useState<Thread[]>(loadThreads)
  const [threadId, setThreadId] = useState(() => localStorage.getItem('parallax.current') ?? newId())
  const [turns, setTurns] = useState<Turn[]>([])
  const [selected, setSelected] = useState<{ turn: string; stage: string }>()
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const bottom = useRef<HTMLDivElement>(null)

  const update = (id: string, fn: (t: Turn) => Turn) => setTurns((ts) => ts.map((t) => (t.id === id ? fn(t) : t)))

  useEffect(() => {
    localStorage.setItem('parallax.current', threadId)
    setSelected(undefined)
    fetch(`/api/threads/${threadId}`).then((r) => r.json()).then((data) => {
      const restored: Turn[] = []
      for (let i = 0; i < data.messages.length; i += 2) {
        restored.push({ ...newTurn(data.messages[i].replace(/^User: /, '')), stages: [], history: true, done: true,
          answer: (data.messages[i + 1] ?? '').replace(/^Assistant: /, '') })
      }
      if (data.pending) {
        const t = apply(newTurn('(waiting for your approval)'), { type: 'approval', requests: data.pending })
        restored.push({ ...t, stages: t.stages.slice(1) })
      }
      setTurns(restored)
    }).catch(() => setTurns([]))
  }, [threadId])

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [turns])

  async function run(turnId: string, body: object) {
    setBusy(true)
    try {
      await stream({ thread_id: threadId, ...body }, (ev: ServerEvent) => update(turnId, (t) => apply(t, ev)))
    } catch (e) {
      update(turnId, (t) => apply(t, { type: 'error', message: String(e) }))
    }
    setBusy(false)
  }

  function ask(q: string) {
    q = q.trim()
    if (!q || busy) return
    const turn = newTurn(q)
    setTurns((ts) => [...ts, turn])
    setInput('')
    if (!threads.some((t) => t.id === threadId)) {
      const next = [{ id: threadId, title: q.slice(0, 48) }, ...threads].slice(0, 30)
      setThreads(next); localStorage.setItem('parallax.threads', JSON.stringify(next))
    }
    run(turn.id, { question: q })
  }

  function answerApproval(turn: Turn, d: 'approve' | 'reject') {
    update(turn.id, (t) => decide(t, d))
    run(turn.id, { decisions: turn.approval!.map(() => d) })
  }

  function removeThread(id: string) {
    const next = threads.filter((t) => t.id !== id)
    setThreads(next); localStorage.setItem('parallax.threads', JSON.stringify(next))
    if (id === threadId) setThreadId(newId())
  }

  const sel = selected && turns.find((t) => t.id === selected.turn)?.stages.find((s) => s.id === selected.stage)

  return (
    <div className="flex min-h-0 flex-1">
      {/* conversations */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-slate-50/70 md:flex">
        <div className="p-3">
          <button onClick={() => !busy && setThreadId(newId())}
            className="flex w-full items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium shadow-xs hover:border-slate-300">
            <Plus className="size-4" /> New conversation
          </button>
        </div>
        <nav className="flex-1 space-y-0.5 overflow-y-auto px-3 pb-3">
          {threads.map((t) => (
            <div key={t.id} className={`group flex items-center rounded-lg ${t.id === threadId ? 'bg-white shadow-xs ring-1 ring-slate-200' : 'hover:bg-white/70'}`}>
              <button onClick={() => !busy && setThreadId(t.id)} className="flex min-w-0 flex-1 items-center gap-2 px-3 py-2 text-left text-sm text-slate-600">
                <MessageSquare className="size-3.5 shrink-0 text-slate-400" />
                <span className="truncate">{t.title}</span>
              </button>
              <button onClick={() => removeThread(t.id)} aria-label="Remove from list"
                className="mr-1 rounded p-1 text-slate-300 opacity-0 group-hover:opacity-100 hover:text-slate-600">
                <Trash2 className="size-3.5" />
              </button>
            </div>
          ))}
        </nav>
        <p className="border-t border-slate-200 px-4 py-3 text-xs leading-relaxed text-slate-400">
          Conversations are stored in Postgres by LangGraph’s checkpointer, so they survive restarts.
        </p>
      </aside>

      {/* conversation */}
      <main className="flex min-w-0 flex-1 flex-col">
        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl px-6 py-10">
            {turns.length === 0 && (
              <div className="pt-8">
                <h1 className="text-3xl font-semibold tracking-tight text-slate-900">Ask your ride data anything.</h1>
                <p className="mt-3 max-w-xl text-slate-500">
                  A router hands each request to the right agent: an SQL analyst checked by an LLM judge, or an ETL agent
                  that asks before it deletes. Every step shows up live; click a step to see inside it.
                </p>
                <div className="mt-8 grid gap-3 sm:grid-cols-2">
                  {EXAMPLES.map(({ icon: Icon, agent, q }) => (
                    <button key={q} onClick={() => ask(q)}
                      className="group rounded-xl border border-slate-200 p-4 text-left transition hover:border-indigo-200 hover:bg-indigo-50/40 hover:shadow-sm">
                      <span className="flex items-center gap-1.5 text-xs font-medium text-slate-400 group-hover:text-indigo-600">
                        <Icon className="size-3.5" /> {agent}
                      </span>
                      <span className="mt-1.5 block text-sm text-slate-700">{q}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="space-y-10">
              {turns.map((turn) => (
                <article key={turn.id} className="space-y-4">
                  <div className="flex justify-end">
                    <p className="max-w-[80%] rounded-2xl rounded-br-md bg-slate-100 px-4 py-2.5 text-[15px] text-slate-800">{turn.question}</p>
                  </div>

                  {!turn.history && (
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                      <div className="mb-3 flex items-center justify-between text-xs text-slate-400">
                        <span className="font-medium tracking-wide uppercase">
                          {turn.route ? AGENT[turn.route.destination] : 'Routing'}
                        </span>
                        {turn.done && !turn.error && (
                          <span>{turn.total.toFixed(1)}s · {turn.llmCalls} LLM call{turn.llmCalls === 1 ? '' : 's'}
                            {turn.fallbacks > 0 && <span className="text-rose-500"> · {turn.fallbacks} fallback{turn.fallbacks > 1 ? 's' : ''}</span>}
                          </span>
                        )}
                      </div>
                      <PipelineStrip turn={turn} selected={selected?.turn === turn.id ? selected.stage : undefined}
                        onSelect={(s: Stage) => setSelected({ turn: turn.id, stage: s.id })} />
                      <LiveLine turn={turn} />
                    </div>
                  )}

                  {turn.approval && (
                    <div className="rounded-xl border border-amber-200 bg-amber-50 p-4">
                      <p className="flex items-center gap-2 font-medium text-amber-900"><ShieldCheck className="size-4" /> Approve this action?</p>
                      {turn.approval.map((r, i) => (
                        <p key={i} className="mt-2 font-mono text-sm text-amber-900">{r.name}({JSON.stringify(r.args)})</p>
                      ))}
                      <p className="mt-2 text-sm text-amber-800/80">The ETL agent is paused. Its state is saved, so this can wait, even across a server restart.</p>
                      <div className="mt-3 flex gap-2">
                        <button disabled={busy} onClick={() => answerApproval(turn, 'approve')}
                          className="rounded-lg bg-slate-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-slate-700 disabled:opacity-40">Approve</button>
                        <button disabled={busy} onClick={() => answerApproval(turn, 'reject')}
                          className="rounded-lg border border-slate-300 bg-white px-4 py-1.5 text-sm font-medium hover:bg-slate-50 disabled:opacity-40">Reject</button>
                      </div>
                    </div>
                  )}

                  {turn.answer && <Answer text={turn.answer} />}
                  {turn.error && <p className="rounded-lg bg-rose-50 px-4 py-3 font-mono text-sm text-rose-700">{turn.error}</p>}
                </article>
              ))}
            </div>
            <div ref={bottom} />
          </div>
        </div>

        <form onSubmit={(e) => { e.preventDefault(); ask(input) }} className="mx-auto w-full max-w-3xl px-6 pb-6">
          <div className="flex items-end gap-2 rounded-2xl border border-slate-200 bg-white p-2 shadow-sm focus-within:border-indigo-300 focus-within:ring-4 focus-within:ring-indigo-50">
            <textarea value={input} onChange={(e) => setInput(e.target.value)} rows={1} aria-label="Message"
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(input) } }}
              placeholder="Ask about rides, fares, drivers… or ask to load and transform CSV data"
              className="max-h-40 min-h-10 flex-1 resize-none bg-transparent px-3 py-2 text-[15px] outline-none placeholder:text-slate-400" />
            <button disabled={busy || !input.trim()} aria-label="Send"
              className="grid size-10 place-items-center rounded-xl bg-slate-900 text-white transition hover:bg-slate-700 disabled:bg-slate-200">
              <ArrowUp className="size-5" />
            </button>
          </div>
        </form>
      </main>

      {sel && <StageDrawer stage={sel} onClose={() => setSelected(undefined)} />}
    </div>
  )
}
