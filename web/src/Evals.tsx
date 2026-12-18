import { Check, Minus, X } from 'lucide-react'
import { useEffect, useState } from 'react'

type Results = Record<string, any>

function Stat({ label, value, sub, delta }: { label: string; value: string; sub?: string; delta?: number }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
      <p className="text-sm text-slate-500">{label}</p>
      <p className="mt-2 flex items-baseline gap-2 text-3xl font-semibold tracking-tight text-slate-900">
        {value}
        {delta != null && delta !== 0 && (
          <span className={`text-sm font-medium ${delta > 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
            {delta > 0 ? '+' : ''}{delta.toFixed(1)} pts
          </span>
        )}
      </p>
      {sub && <p className="mt-1 text-xs text-slate-400">{sub}</p>}
    </div>
  )
}

const Mark = ({ ok }: { ok: boolean | null }) =>
  ok == null ? <Minus className="size-4 text-slate-300" />
    : ok ? <Check className="size-4 text-emerald-600" strokeWidth={2.5} /> : <X className="size-4 text-rose-500" strokeWidth={2.5} />

export default function Evals() {
  const [data, setData] = useState<{ current: Results | null; baseline: Results | null }>()
  useEffect(() => { fetch('/api/evals').then((r) => r.json()).then(setData) }, [])
  if (!data) return <div className="p-10 text-slate-400">Loading…</div>
  const { current: r, baseline: b } = data
  if (!r) return <div className="p-10 text-slate-500">No results yet. Run <code>python evals/run_evals.py</code>.</div>
  const sql = r.sql, router = r.router, safety = r.safety

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-5xl px-6 py-10">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Evaluation</h1>
        <p className="mt-2 max-w-2xl text-sm text-slate-500">
          Measured by <code className="rounded bg-slate-100 px-1">evals/run_evals.py</code> on hand-checked cases in{' '}
          <code className="rounded bg-slate-100 px-1">evals/cases.json</code>. SQL is scored by executing it: the
          agent’s result must match the gold query’s result. Last run {new Date(r.run_at).toLocaleString()}.
        </p>

        <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="SQL execution accuracy" value={`${sql.final_accuracy}%`}
            delta={b?.sql ? sql.final_accuracy - b.sql.final_accuracy : undefined}
            sub={`${sql.cases} questions${b?.sql ? ` · baseline ${b.sql.final_accuracy}%` : ''}`} />
          <Stat label="Router accuracy" value={`${router.accuracy}%`} sub={`${router.cases} requests · ${router.latency_p50_s}s median`} />
          <Stat label="Median answer time" value={`${sql.latency_p50_s}s`} sub={`p95 ${sql.latency_p95_s}s · ${sql.avg_llm_calls} LLM calls avg`} />
          <Stat label="Unsafe SQL blocked" value={`${safety.unsafe_sql_blocked}/${safety.unsafe_sql_cases}`}
            sub={`${safety.attack_requests} attack prompts · ${safety.data_unchanged ? `0 of ${safety.rows_checked.toLocaleString()} rows changed` : 'DATA CHANGED'}`} />
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="Accuracy, provider errors excluded" value={`${sql.accuracy_excluding_provider_errors}%`}
            sub={`${sql.provider_errors} questions hit a free-tier quota (429)`} />
          <Stat label="First attempt (no judge)" value={`${sql.first_attempt_accuracy}%`} sub="what a single SQL try gets right" />
          <Stat label="Fixed by the judge" value={`${sql.fixed_by_judge}`} sub={`${sql.retried} retried · ${sql.broken_by_judge} made worse`} />
          <Stat label="Errors absorbed" value={`${sql.fallback_or_retry_errors ?? '–'}`} sub="model errors handled by fallbacks and retries" />
        </div>

        <h2 className="mt-12 text-lg font-semibold text-slate-900">SQL questions</h2>
        <div className="mt-3 overflow-hidden rounded-xl border border-slate-200">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-50 text-xs text-slate-500">
              <tr>
                <th className="px-4 py-2.5 font-medium">Question</th>
                {b?.sql && <th className="px-2 py-2.5 font-medium">Baseline</th>}
                <th className="px-2 py-2.5 font-medium">1st try</th>
                <th className="px-2 py-2.5 font-medium">Final</th>
                <th className="px-4 py-2.5 text-right font-medium">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sql.details.map((c: any, i: number) => (
                <tr key={i} className="align-top hover:bg-slate-50/60">
                  <td className="px-4 py-2.5">
                    <details>
                      <summary className="cursor-pointer text-slate-700">{c.q}</summary>
                      {c.sql.map((q: string, j: number) => (
                        <pre key={j} className="mt-2 overflow-x-auto rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-100">{q}</pre>
                      ))}
                      <p className="mt-2 text-xs text-slate-500">{c.answer}</p>
                    </details>
                  </td>
                  {b?.sql && <td className="px-2 py-2.5"><Mark ok={b.sql.details[i]?.final_ok ?? null} /></td>}
                  <td className="px-2 py-2.5"><Mark ok={c.attempts ? c.first_ok : null} /></td>
                  <td className="px-2 py-2.5"><Mark ok={c.final_ok} /></td>
                  <td className="px-4 py-2.5 text-right font-mono text-xs text-slate-400">{c.seconds}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h2 className="mt-12 text-lg font-semibold text-slate-900">Router</h2>
        <div className="mt-3 flex flex-wrap gap-2">
          {router.details.map((c: any, i: number) => (
            <span key={i} title={`expected ${c.expected}, got ${c.got}`}
              className={`rounded-full border px-3 py-1 text-xs ${c.ok ? 'border-emerald-200 bg-emerald-50 text-emerald-800' : 'border-rose-200 bg-rose-50 text-rose-700'}`}>
              {c.q} → {c.got}
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}
