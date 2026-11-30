'use client'

import { useRef, useState } from 'react'
import useSWR from 'swr'
import {
  Activity, ArrowUpLeft, AudioLines, Bot, ChevronDown, CircleHelp,
  Command, Cpu, FolderOpen, HardDrive, History, Languages, LockKeyhole,
  MoreHorizontal, PanelLeftClose, Plus, RotateCw, Search, Settings2, ShieldCheck,
  Sparkles, WandSparkles,
} from 'lucide-react'
import { DOCTOR_API_URL, fetchDoctorApi, streamDoctorChat } from '@/lib/doctor-api'
import type { BackendHealth, ChatMessage, ModelInfo } from '@/lib/doctor-api'
import { copy } from '@/lib/doctor-copy'
import type { Locale } from '@/lib/doctor-copy'
import { ChatComposer } from '@/components/chat-composer'
import { CodingConsole } from '@/components/coding-console'
import { TaskCenter } from '@/components/task-center'
import { ModelCenter } from '@/components/model-center'

type ChatItem = { role: 'user' | 'assistant'; text: string }
type Section = 'chat' | 'tasks' | 'memory' | 'coding' | 'research' | 'files' | 'settings' | 'connection'
type ModelList = { models: ModelInfo[] }
type ManagedModel = { model_key: string; model_id: string; provider_id: string; available: boolean; is_active: boolean }
type ModelCenterState = {
  models: ManagedModel[]
  active_model: ManagedModel | null
  providers: { provider_id: string; enabled: boolean; connection_status: string }[]
}

const agents = [
  { icon: Bot, key: 'assistant', color: 'mint' },
  { icon: Command, key: 'coding', color: 'violet' },
  { icon: Search, key: 'research', color: 'blue' },
  { icon: FolderOpen, key: 'fileAgent', color: 'amber' },
] as const

export function DoctorWorkspace() {
  const [locale, setLocale] = useState<Locale>('fa')
  const [message, setMessage] = useState('')
  const [messages, setMessages] = useState<ChatItem[]>([])
  const [section, setSection] = useState<Section>('chat')
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [modelOpen, setModelOpen] = useState(false)
  const [selectedModel, setSelectedModel] = useState('')
  const [isStreaming, setIsStreaming] = useState(false)
  const [chatError, setChatError] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const t = copy[locale]

  const { data: health, error: healthError, isLoading: healthLoading, mutate: refreshHealth } = useSWR<BackendHealth>(
    `${DOCTOR_API_URL}/health`,
    () => fetchDoctorApi<BackendHealth>('/health'),
    { refreshInterval: 5000, errorRetryCount: 0, revalidateOnFocus: true },
  )
  const ollamaConnected = health?.ollama === 'connected'
  const { data: modelData, error: modelError, mutate: refreshModels } = useSWR<ModelList>(
    ollamaConnected ? `${DOCTOR_API_URL}/models` : null,
    () => fetchDoctorApi<ModelList>('/models'),
    { errorRetryCount: 0, revalidateOnFocus: true },
  )
  const models = modelData?.models ?? []
  const backendConnected = health?.ok === true
  const { data: modelCenterData, mutate: refreshModelCenter } = useSWR<ModelCenterState>(
    backendConnected ? `${DOCTOR_API_URL}/model-center` : null,
    () => fetchDoctorApi<ModelCenterState>('/model-center'),
    { revalidateOnFocus: true, refreshInterval: 15_000 },
  )
  const selectedManagedModel = selectedModel
    ? modelCenterData?.models.find((item) => item.model_id === selectedModel)
    : modelCenterData?.active_model
  const model = selectedModel || modelCenterData?.active_model?.model_id || models[0]?.name || ''
  const modelProviderId = selectedModel && models.some((item) => item.name === selectedModel)
    ? 'ollama'
    : selectedManagedModel?.provider_id ?? 'ollama'
  const selectedProvider = modelCenterData?.providers.find((provider) => provider.provider_id === modelProviderId)
  const modelReady = modelProviderId === 'ollama'
    ? Boolean(ollamaConnected && model)
    : Boolean(selectedManagedModel?.available && selectedProvider?.enabled && selectedProvider.connection_status === 'connected')
  const isEmpty = messages.length === 0
  const serviceStatus = healthLoading
    ? t.backendChecking
    : !backendConnected
      ? t.backendOffline
        : modelReady
          ? t.connected
          : ollamaConnected
            ? t.ollamaConnected
            : t.ollamaOffline


  const newChat = () => {
    abortRef.current?.abort()
    abortRef.current = null
    setIsStreaming(false)
    setMessages([])
    setChatError(null)
    setMessage('')
    setSection('chat')
  }

  const selectSection = (next: Section) => {
    if (next !== 'chat' && isStreaming) abortRef.current?.abort()
    if (next === 'settings') setSelectedModel('')
    setSection(next)
  }

  const sendMessage = async () => {
    const text = message.trim()
    if (!text || !modelReady || !model || isStreaming) return

    const history: ChatMessage[] = messages
      .filter((item) => item.text.trim().length > 0)
      .map((item) => ({ role: item.role, content: item.text }))
    const controller = new AbortController()
    abortRef.current = controller
    let assistantText = ''

    setSection('chat')
    setChatError(null)
    setMessage('')
    setIsStreaming(true)
    setMessages((current) => [...current, { role: 'user', text }, { role: 'assistant', text: '' }])

    try {
      await streamDoctorChat({
        model,
        provider_id: modelProviderId,
        message: text,
        history,
        system_prompt: locale === 'fa'
          ? 'تو دستیار محلی DOCTOR AI هستی. به فارسی پاسخ بده، مگر اینکه کاربر زبان دیگری بخواهد. ادعا نکن به فایل‌ها یا سیستم‌عامل دسترسی داری.'
          : 'You are DOCTOR AI, a local assistant. Reply in English unless the user requests another language. Never claim access to files or the operating system.',
        options: { temperature: 0.7, num_ctx: 8192, num_predict: 1024 },
      }, (token) => {
        assistantText += token
        setMessages((current) => current.map((item, index) =>
          index === current.length - 1 && item.role === 'assistant' ? { ...item, text: assistantText } : item,
        ))
      }, controller.signal)
      if (!assistantText.trim()) {
        setMessages((current) => current.map((item, index) =>
          index === current.length - 1 && item.role === 'assistant' ? { ...item, text: t.emptyResponse } : item,
        ))
      }
    } catch (error) {
      const aborted = error instanceof DOMException && error.name === 'AbortError'
      if (!aborted) {
        const detail = error instanceof Error ? error.message : t.unknownError
        setChatError(detail.includes('Selected model was not found') ? t.modelMissing : detail)
      }
      if (!assistantText) {
        setMessages((current) => current.filter((item, index) => !(index === current.length - 1 && item.role === 'assistant' && !item.text)))
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null
      setIsStreaming(false)
    }
  }

  const cancelGeneration = () => abortRef.current?.abort()
  const retryConnection = () => {
    void refreshHealth()
    void refreshModelCenter()
    if (ollamaConnected) void refreshModels()
  }

  return (
    <main className="doctor-shell" lang={locale} dir={locale === 'fa' ? 'rtl' : 'ltr'}>
      {sidebarOpen && <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-mark"><AudioLines size={21} strokeWidth={2.1} /></div>
          <div className="brand-copy"><strong>DOCTOR <span>AI</span></strong><small>{t.appSubtitle}</small></div>
          <button className="icon-button collapse-button" aria-label={t.closeSidebar} onClick={() => setSidebarOpen(false)}><PanelLeftClose size={17} /></button>
        </div>
        <button className="new-chat" onClick={newChat}><Plus size={17} /> {t.newChat} <span>⌘ K</span></button>
        <div className="side-section">
          <div className="section-label">{t.workspace}<MoreHorizontal size={16} /></div>
          <button className={`nav-item ${section === 'chat' ? 'selected' : ''}`} onClick={() => selectSection('chat')}><Sparkles size={16} /> {t.assistant}</button>
          <button className={`nav-item ${section === 'tasks' ? 'selected' : ''}`} onClick={() => selectSection('tasks')}><Activity size={16} /> {t.tasks}</button>
          <button className={`nav-item ${section === 'memory' ? 'selected' : ''}`} onClick={() => selectSection('memory')}><History size={16} /> {t.memory}<span className="nav-count">{t.comingSoon}</span></button>
        </div>
        <div className="side-section agents-section">
          <div className="section-label">{t.agents}<button aria-label={t.comingSoon} disabled title={t.comingSoon}><Plus size={15} /></button></div>
          {agents.map(({ icon: Icon, key, color }) => (
            <button
              key={key}
              className={`agent-item ${key !== 'assistant' && key !== 'coding' ? 'not-ready' : ''}`}
              disabled={key !== 'assistant' && key !== 'coding'}
              onClick={() => key === 'assistant' ? selectSection('chat') : key === 'coding' && selectSection('coding')}
              title={key === 'assistant' ? t.chatReady : key === 'coding' ? t.consoleTitle : t.comingSoon}
            >
              <span className={`agent-icon ${color}`}><Icon size={15} /></span>
              <span className="agent-label">{t[key]}</span>
              <span className={`agent-status ${key === 'assistant' && ollamaConnected ? 'ready' : ''}`}>
                {key === 'assistant' ? serviceStatus : key === 'coding' ? t.consoleReady : t.comingSoon}
              </span>
            </button>
          ))}
        </div>
        <div className="sidebar-spacer" />
        <div className="storage-card">
          <div className="storage-top"><HardDrive size={15} /><span>{t.modelLibrary}</span><span className={`storage-dot ${ollamaConnected ? 'storage-online' : ''}`} /></div>
          <strong>{models.length ? `${models.length} ${t.installedModels}` : t.noModel}</strong>
          <div className="storage-caption"><span>{t.suggestedStorage}</span></div>
        </div>
        <button className="profile-row" onClick={() => selectSection('settings')}>
          <div className="avatar">{t.userInitial}</div><div className="profile-copy"><strong>{t.profile}</strong><small>{t.localPrivate}</small></div>
          <Settings2 size={17} className="profile-settings" />
        </button>
      </aside>}

      <section className="main-panel">
        <header className="topbar">
          <div className="top-left">
            {!sidebarOpen && <button className="icon-button" aria-label={t.openSidebar} onClick={() => setSidebarOpen(true)}><PanelLeftClose size={17} /></button>}
            <div className={`connection-pill ${ollamaConnected ? 'connection-online' : ''}`}>
              <span className={ollamaConnected ? 'online-dot' : 'offline-dot'} />
              <span>{serviceStatus}</span><span className="pill-divider" />
              <span className="local-tag"><LockKeyhole size={12} /> {t.localMode}</span>
            </div>
          </div>
          <div className="top-right">
            <button className="language-button" onClick={() => setLocale((current) => current === 'fa' ? 'en' : 'fa')} aria-label={locale === 'fa' ? 'Switch to English' : 'تغییر زبان به فارسی'}>
              <Languages size={15} /> {locale === 'fa' ? 'EN' : 'FA'}
            </button>
            <button className="icon-button help-button" aria-label={t.help} title={t.help} disabled><CircleHelp size={17} /></button>
            <div className="top-avatar">{t.userInitial}</div>
          </div>
        </header>

        {section === 'coding' ? (
          <CodingConsole locale={locale} labels={t} model={model} models={models} connected={ollamaConnected} />
        ) : section === 'tasks' ? (
          <TaskCenter locale={locale} copy={t} model={model} providerId={modelProviderId} canRunTasks={modelReady} onReturn={() => selectSection('chat')} />
        ) : section === 'settings' ? (
          <ModelCenter labels={t} onReturn={() => selectSection('chat')} />
        ) : section !== 'chat' ? (
          <SectionNotice title={section === 'memory' ? t.historyTitle : t.sectionTitle} description={t.sectionBody} returnLabel={t.returnToChat} onReturn={() => selectSection('chat')} />
        ) : <>
          <div className={`conversation ${isEmpty ? 'empty' : ''}`}>
            {isEmpty ? <Welcome t={t} onPrompt={setMessage} /> : <div className="message-list" aria-live="polite">
              {messages.map((item, index) => (
                <article key={`${item.role}-${index}`} className={`message ${item.role}`}>
                  <div className="message-avatar">{item.role === 'assistant' ? <AudioLines size={16} /> : t.userInitial}</div>
                  <div className="message-body">
                    <div className="message-meta">{item.role === 'assistant' ? t.messageFromDoctor : t.messageFromYou}<span>{item.role === 'assistant' ? 'Ollama' : ''}</span></div>
                    <p>{item.text || (isStreaming && index === messages.length - 1 ? <span className="streaming-indicator"><i />{t.thinking}</span> : '')}</p>
                  </div>
                </article>
              ))}
            </div>}
          </div>
          <div className="composer-area">
            {chatError && <div className="api-error" role="alert"><span>{chatError}</span><button onClick={() => setChatError(null)}>{t.retryLabel}</button></div>}
            {modelError && !chatError && <div className="api-error" role="status">{t.modelError}</div>}
            {healthError && <div className="api-error" role="status">{t.backendError}</div>}
            <ChatComposer
              t={t}
              message={message}
              onMessageChange={setMessage}
              onSend={sendMessage}
              onCancel={cancelGeneration}
              model={model}
              models={models}
              modelOpen={modelOpen}
              onModelOpenChange={setModelOpen}
              onModelChange={setSelectedModel}
              canSend={modelReady}
              isStreaming={isStreaming}
            />
            <div className="composer-foot"><span><LockKeyhole size={12} /> {t.privacy}</span><span>{t.keyboardHint}</span></div>
          </div>
        </>}
      </section>

      <aside className="activity-panel">
        <div className="activity-heading"><div><span className="eyebrow">{t.statusTitle}</span><h2>{t.systemReady}</h2></div><button className="icon-button" aria-label={t.retry} onClick={retryConnection}><RotateCw size={16} /></button></div>
        <div className="system-card">
          <div className="system-card-head"><span className="system-icon"><Cpu size={16} /></span><span>{t.modelEngine}</span><span className={`status-badge ${ollamaConnected ? 'online' : 'offline'}`}>{ollamaConnected ? t.connected : t.disconnected}</span></div>
          <div className="system-main">{t.backend}<span>{backendConnected ? t.apiConnected : healthLoading ? t.backendChecking : t.backendOffline}</span></div>
          <div className="system-detail"><span className="tiny-dot" />127.0.0.1:8765</div>
          <div className="system-main model-summary">{t.activeModel}<span>{model || t.noModel}</span></div>
          <button className="connect-button" onClick={retryConnection}>{t.retry}<ArrowUpLeft size={14} /></button>
        </div>
        <div className="panel-section-title"><span>{t.agentsStatus}</span><span className="section-mini-count">{ollamaConnected ? t.available : t.ollamaOffline}</span></div>
        <div className="agent-list">
          <div className="agent-row"><span className="agent-icon mint"><Bot size={15} /></span><span className="agent-row-name">{t.chatReady}</span><span className={`agent-status ${ollamaConnected ? 'ready' : ''}`}>{serviceStatus}</span></div>
          {agents.slice(1).map(({ icon: Icon, key, color }) => (
            <div className="agent-row" key={key}><span className={`agent-icon ${color}`}><Icon size={15} /></span><span className="agent-row-name">{t[key]}</span><span className="agent-status">{key === 'coding' ? t.consoleReady : t.comingSoon}</span></div>
          ))}
        </div>
        <div className="panel-section-title task-title"><span>{t.installedModels}</span><span className="section-mini-count">{models.length}</span></div>
        <div className="task-card">
          {models.length ? models.slice(0, 4).map((item) => <div className="model-row" key={item.name}><span className="model-indicator" /><span>{item.name}</span><span>{formatModelSize(item.size, locale)}</span></div>) : <div className="no-models"><p>{t.noModelsHint}</p><button onClick={retryConnection}>{t.refreshConnection}</button></div>}
        </div>
        <div className="privacy-card"><div className="privacy-icon"><ShieldCheck size={16} /></div><div><strong>{t.protectionTitle}</strong><p>{t.protectionBody}</p></div><span className="privacy-check">✓</span></div>
        <div className="activity-spacer" />
        <div className="resource-footer"><div><span className={`resource-dot ${ollamaConnected ? '' : 'resource-offline'}`} /><span>{t.localOnly}</span></div><span>{t.version}</span></div>
      </aside>
    </main>
  )
}

function Welcome({ t, onPrompt }: { t: (typeof copy)[Locale]; onPrompt: (value: string) => void }) {
  const suggestions = [
    { icon: Cpu, title: t.promptModel, subtitle: t.promptModelSub, color: 'violet', prompt: t.promptModel },
    { icon: WandSparkles, title: t.promptPlan, subtitle: t.promptPlanSub, color: 'mint', prompt: t.promptPlan },
    { icon: ShieldCheck, title: t.promptPrivacy, subtitle: t.promptPrivacySub, color: 'blue', prompt: t.promptPrivacy },
  ]
  return <div className="welcome">
    <div className="welcome-orb"><span className="orb-core"><AudioLines size={29} /></span><i className="orb-ring ring-one" /><i className="orb-ring ring-two" /><i className="orb-dot dot-one" /><i className="orb-dot dot-two" /></div>
    <div className="eyebrow"><span className="eyebrow-line" />{t.welcomeEyebrow}<span className="eyebrow-line" /></div>
    <h1>{t.greeting} <span className="wave">✳</span><br /><span className="headline-muted">{t.welcomeTitle}</span></h1>
    <p className="welcome-description">{t.welcomeDescription}</p>
    <div className="suggestions">{suggestions.map(({ icon: Icon, title, subtitle, color, prompt }) => (
      <button key={title} onClick={() => onPrompt(prompt)}><span className={`suggestion-icon ${color}`}><Icon size={17} /></span><span><strong>{title}</strong><small>{subtitle}</small></span><ArrowUpLeft size={15} /></button>
    ))}</div>
    <div className="preview-note"><span className="note-spark">✦</span>{t.previewNote}</div>
  </div>
}

function SectionNotice({ title, description, returnLabel, onReturn }: { title: string; description: string; returnLabel: string; onReturn: () => void }) {
  return <div className="section-state"><div className="section-state-icon"><Settings2 size={22} /></div><span className="eyebrow">DOCTOR AI</span><h1>{title}</h1><p>{description}</p><button onClick={onReturn}>{returnLabel}<ArrowUpLeft size={15} /></button></div>
}

function formatModelSize(size: number, locale: Locale) {
  if (!Number.isFinite(size) || size <= 0) return ''
  const gigabytes = size / 1_000_000_000
  return new Intl.NumberFormat(locale === 'fa' ? 'fa-IR' : 'en-US', { maximumFractionDigits: 1 }).format(gigabytes) + ' GB'
}
