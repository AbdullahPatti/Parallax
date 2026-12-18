import { useState } from 'react'
import Chat from './Chat'
import Evals from './Evals'

const TABS = { chat: 'Chat', evals: 'Evals' } as const
type Tab = keyof typeof TABS

export default function App() {
  const [tab, setTab] = useState<Tab>(() => (location.hash === '#evals' ? 'evals' : 'chat'))
  const go = (t: Tab) => { setTab(t); history.replaceState(null, '', t === 'chat' ? '#' : '#evals') }

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-8 border-b border-slate-200 px-5">
        <a href="#" onClick={() => go('chat')} className="flex items-center gap-2.5 font-semibold tracking-tight text-slate-900">
          <img src="/favicon.svg" alt="" className="size-6" />
          Parallax
        </a>
        <nav className="flex gap-1" aria-label="Sections">
          {(Object.keys(TABS) as Tab[]).map((t) => (
            <button key={t} onClick={() => go(t)} aria-current={tab === t ? 'page' : undefined}
              className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${tab === t ? 'bg-slate-100 text-slate-900' : 'text-slate-500 hover:text-slate-800'}`}>
              {TABS[t]}
            </button>
          ))}
        </nav>
        <p className="ml-auto hidden text-xs text-slate-400 sm:block">LangGraph · LangChain · Pydantic · PostgreSQL</p>
      </header>
      {tab === 'chat' ? <Chat /> : <Evals />}
    </div>
  )
}
