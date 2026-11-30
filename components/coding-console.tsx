'use client'

import { useRef, useState } from 'react'
import { ArrowUpLeft, Command, CornerDownLeft, LoaderCircle, Trash2 } from 'lucide-react'
import { streamDoctorChat } from '@/lib/doctor-api'
import type { Locale, copy } from '@/lib/doctor-copy'
import type { ModelInfo } from '@/lib/doctor-api'

type Line = { id: number; kind: 'command' | 'output' | 'error' | 'assistant'; text: string }
type Copy = (typeof copy)[Locale]

export function CodingConsole({ locale, labels, model, models, connected }: {
  locale: Locale
  labels: Copy
  model: string
  models: ModelInfo[]
  connected: boolean
}) {
  const [input, setInput] = useState('')
  const [lines, setLines] = useState<Line[]>([])
  const [busy, setBusy] = useState(false)
  const nextId = useRef(0)
  const abortRef = useRef<AbortController | null>(null)
  const t = labels
  const pushLine = (kind: Line['kind'], text: string) => {
    setLines((current) => [...current, { id: nextId.current++, kind, text }])
  }

  const submit = async () => {
    const command = input.trim()
    if (!command || busy) return
    setInput('')
    pushLine('command', command)
    const [verb, ...rest] = command.split(/\s+/)
    const argument = rest.join(' ')

    if (verb === 'clear') {
      setLines([])
      return
    }
    if (verb === 'help') {
      pushLine('output', t.consoleHelp)
      return
    }
    if (verb === 'status') {
      pushLine('output', `${t.backend}: ${connected ? t.connected : t.disconnected} · ${t.activeModel}: ${model || t.noModel}`)
      return
    }
    if (verb === 'models') {
      pushLine('output', models.length ? models.map((item) => item.name).join('\n') : t.noModels)
      return
    }
    if (verb !== 'ask' || !argument) {
      pushLine('error', t.consoleUnknown)
      return
    }
    if (!connected || !model) {
      pushLine('error', t.consoleNeedsModel)
      return
    }

    const id = nextId.current++
    setLines((current) => [...current, { id, kind: 'assistant', text: '' }])
    const controller = new AbortController()
    abortRef.current = controller
    setBusy(true)
    let responseText = ''
    try {
      await streamDoctorChat({
        model,
        provider_id: 'ollama',
        message: argument,
        history: [],
        system_prompt: locale === 'fa'
          ? 'تو دستیار کدنویسی DOCTOR AI هستی. به درخواست برنامه‌نویسی پاسخ بده، کد یا patch پیشنهادی را در متن ارائه کن و مراحل اعمال دستی را توضیح بده. ادعا نکن فایل را تغییر داده‌ای یا دستور سیستم را اجرا کرده‌ای؛ به محیط فایل و shell دسترسی نداری.'
          : 'You are the DOCTOR AI coding assistant. Answer programming requests with suggested code or patches and explain how to apply them manually. Never claim you modified files or ran system commands; you have no filesystem or shell access.',
        options: { temperature: 0.3, num_ctx: 8192, num_predict: 2048 },
      }, (token) => {
        responseText += token
        setLines((current) => current.map((line) => line.id === id ? { ...line, text: responseText } : line))
      }, controller.signal)
      if (!responseText.trim()) setLines((current) => current.map((line) => line.id === id ? { ...line, text: t.emptyResponse } : line))
    } catch (error) {
      if (!(error instanceof DOMException && error.name === 'AbortError')) {
        const message = error instanceof Error ? error.message : t.unknownError
        setLines((current) => current.map((line) => line.id === id ? { ...line, kind: 'error', text: message } : line))
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null
      setBusy(false)
    }
  }

  return <section className="coding-console" aria-label={t.consoleTitle}>
    <header className="console-heading">
      <div className="console-title-icon"><Command size={18} /></div>
      <div><span className="eyebrow">DOCTOR AI · {t.coding}</span><h1>{t.consoleTitle}</h1></div>
      <span className={`console-status ${connected && model ? 'ready' : ''}`}><i />{connected && model ? t.connected : t.ollamaOffline}</span>
    </header>
    <div className="console-safety"><span>i</span><p>{t.consoleSafety}</p></div>
    <div className="console-window" dir="ltr" aria-live="polite">
      <div className="console-window-bar"><span /><span /><span /><code>doctor-ai — {model || 'local'}</code><button type="button" onClick={() => setLines([])} aria-label={t.consoleClear} title={t.consoleClear}><Trash2 size={14} /></button></div>
      <div className="console-output" role="log" aria-label={t.consoleOutput}>
        {lines.length === 0 && <div className="console-welcome"><span className="console-prompt">$</span> {t.consoleWelcome}<br /><span className="console-hint">{t.consoleHint}</span></div>}
        {lines.map((line) => <div className={`console-line ${line.kind}`} key={line.id}>
          {line.kind === 'command' && <span className="console-prompt">$</span>}
          {line.kind === 'assistant' && <span className="console-label">AI</span>}
          {line.kind === 'assistant' && busy && !line.text ? <LoaderCircle className="console-spinner" size={14} /> : <pre>{line.text}</pre>}
        </div>)}
      </div>
      <form className="console-form" onSubmit={(event) => { event.preventDefault(); void submit() }}>
        <label className="console-prompt" htmlFor="console-command">$</label>
        <input id="console-command" value={input} onChange={(event) => setInput(event.target.value)} placeholder={t.consolePlaceholder} autoComplete="off" spellCheck={false} disabled={busy} onKeyDown={(event) => { if (event.key === 'Enter' && (event.nativeEvent.isComposing || event.keyCode === 229)) event.preventDefault() }} />
        {busy ? <button type="button" aria-label={t.stop} onClick={() => abortRef.current?.abort()}><span>{t.stop}</span></button> : <button type="submit" disabled={!input.trim()} aria-label={t.consoleRun}><CornerDownLeft size={15} /><span>{t.consoleRun}</span></button>}
      </form>
    </div>
    <div className="console-foot"><span>{t.consoleCommands}</span><button type="button" onClick={() => setInput('ask ')}>{t.consoleTry}<ArrowUpLeft size={14} /></button></div>
  </section>
}
