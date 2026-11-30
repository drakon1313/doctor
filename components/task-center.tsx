'use client'

import { useEffect, useState } from 'react'
import useSWR from 'swr'
import { Activity, CircleCheck, CircleX, LoaderCircle, Play, RotateCw, Square, X } from 'lucide-react'
import { DOCTOR_API_URL, fetchDoctorApi } from '@/lib/doctor-api'
import type { Locale } from '@/lib/doctor-copy'

type TaskStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
type TaskRecord = {
  task_id: string
  title: string
  task_type: string
  status: TaskStatus
  progress: number
  created_at: string
  started_at: string | null
  finished_at: string | null
  error: string | null
  result: string | null
}
type TaskLog = { log_id: string; message: string; created_at: string }
type TaskListResponse = { tasks: TaskRecord[] }
type TaskDetailResponse = { task: TaskRecord; logs: TaskLog[] }
type AgentInfo = { agent_id: string; name: string; enabled: boolean; required_capabilities: string[] }
type AgentListResponse = { agents: AgentInfo[] }
type TaskCenterCopy = {
  tasks: string
  taskIntro: string
  taskPrompt: string
  taskAgent: string
  taskModel: string
  createTask: string
  creatingTask: string
  taskHistory: string
  taskEmpty: string
  taskSelect: string
  taskCancel: string
  taskRetry: string
  taskProgress: string
  taskLogs: string
  taskResult: string
  taskError: string
  taskNoModel: string
  taskApiError: string
  taskStatusPending: string
  taskStatusRunning: string
  taskStatusCompleted: string
  taskStatusFailed: string
  taskStatusCancelled: string
  returnToChat: string
}

export function TaskCenter({
  locale,
  copy,
  model,
  providerId,
  canRunTasks,
  onReturn,
}: {
  locale: Locale
  copy: TaskCenterCopy
  model: string
  providerId: string
  canRunTasks: boolean
  onReturn: () => void
}) {
  const [message, setMessage] = useState('')
  const [agentId, setAgentId] = useState('general-assistant')
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [liveTask, setLiveTask] = useState<TaskRecord | null>(null)
  const { data: taskData, error: taskError, isLoading, mutate: refreshTasks } = useSWR<TaskListResponse>(
    `${DOCTOR_API_URL}/tasks`,
    () => fetchDoctorApi<TaskListResponse>('/tasks'),
    { refreshInterval: (data) => data?.tasks.some((task) => ['pending', 'running'].includes(task.status)) ? 1500 : 10000 },
  )
  const { data: agentData } = useSWR<AgentListResponse>(
    `${DOCTOR_API_URL}/agents`,
    () => fetchDoctorApi<AgentListResponse>('/agents'),
    { refreshInterval: 30_000 },
  )
  const { data: detail, mutate: refreshDetail } = useSWR<TaskDetailResponse>(
    selectedTaskId ? `${DOCTOR_API_URL}/tasks/${selectedTaskId}` : null,
    () => fetchDoctorApi<TaskDetailResponse>(`/tasks/${selectedTaskId}`),
    { refreshInterval: 2000 },
  )
  const tasks = taskData?.tasks ?? []
  const selectedTask = (liveTask?.task_id === selectedTaskId ? liveTask : detail?.task)
    ?? tasks.find((task) => task.task_id === selectedTaskId)
    ?? null
  const agents = agentData?.agents.filter((agent) => agent.enabled && agent.required_capabilities.includes('chat')) ?? []

  useEffect(() => {
    if (!selectedTaskId || typeof EventSource === 'undefined') return
    const source = new EventSource(`${DOCTOR_API_URL}/tasks/${selectedTaskId}/events`)
    const handleEvent = (event: Event) => {
      const messageEvent = event as MessageEvent<string>
      try {
        const nextTask = JSON.parse(messageEvent.data) as TaskRecord
        if (nextTask.task_id === selectedTaskId) {
          setLiveTask(nextTask)
          void refreshTasks()
          void refreshDetail()
        }
      } catch {
        setActionError(copy.taskApiError)
      }
    }
    for (const eventName of ['created', 'updated', 'completed', 'failed', 'cancelled']) {
      source.addEventListener(eventName, handleEvent)
    }
    return () => source.close()
  }, [selectedTaskId, refreshTasks, refreshDetail, copy.taskApiError])

  const submitTask = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const taskPrompt = message.trim()
    if (!taskPrompt || !model || !canRunTasks || submitting) return
    setSubmitting(true)
    setActionError(null)
    try {
      const response = await fetch(`${DOCTOR_API_URL}/tasks`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'omit',
        body: JSON.stringify({
          title: taskPrompt.split('\n')[0].slice(0, 120) || copy.tasks,
          agent_id: agentId,
          model,
          provider_id: providerId,
          message: taskPrompt,
        }),
      })
      const payload = await response.json().catch(() => null)
      if (!response.ok) {
        const detail = typeof payload?.detail === 'string' ? payload.detail : copy.taskApiError
        throw new Error(detail)
      }
      const task = payload?.task as TaskRecord | undefined
      if (!task?.task_id) throw new Error(copy.taskApiError)
      setMessage('')
      setLiveTask(task)
      setSelectedTaskId(task.task_id)
      await refreshTasks()
    } catch (error) {
      setActionError(error instanceof Error ? error.message : copy.taskApiError)
    } finally {
      setSubmitting(false)
    }
  }

  const cancelTask = async (taskId: string) => {
    setActionError(null)
    try {
      const response = await fetch(`${DOCTOR_API_URL}/tasks/${taskId}/cancel`, {
        method: 'POST',
        credentials: 'omit',
      })
      const payload = await response.json().catch(() => null)
      if (!response.ok) {
        const detail = typeof payload?.detail === 'string' ? payload.detail : copy.taskApiError
        throw new Error(detail)
      }
      setLiveTask(payload.task as TaskRecord)
      await Promise.all([refreshTasks(), refreshDetail()])
    } catch (error) {
      setActionError(error instanceof Error ? error.message : copy.taskApiError)
    }
  }

  const retryTasks = () => {
    setActionError(null)
    void refreshTasks()
  }

  return (
    <section className="task-center" aria-labelledby="task-center-title">
      <div className="task-center-header">
        <div>
          <span className="eyebrow">DOCTOR AI</span>
          <h1 id="task-center-title">{copy.tasks}</h1>
          <p>{copy.taskIntro}</p>
        </div>
        <button className="icon-button" type="button" aria-label={copy.taskRetry} onClick={retryTasks}>
          <RotateCw size={16} />
        </button>
      </div>

      <div className="task-center-grid">
        <div className="task-center-main">
          <form className="task-create-form" onSubmit={submitTask}>
            <label htmlFor="task-prompt">{copy.taskPrompt}</label>
            <textarea
              id="task-prompt"
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              placeholder={copy.taskPrompt}
              maxLength={12_000}
              required
              dir="auto"
            />
            <div className="task-form-controls">
              <label className="task-select-label" htmlFor="task-agent">{copy.taskAgent}</label>
              <select id="task-agent" value={agentId} onChange={(event) => setAgentId(event.target.value)}>
                {agents.map((agent) => <option value={agent.agent_id} key={agent.agent_id}>{agent.name}</option>)}
              </select>
              <span className="task-model-label">{copy.taskModel}: <b dir="ltr">{model || copy.taskNoModel}</b></span>
              <button type="submit" className="task-submit" disabled={!message.trim() || !model || !canRunTasks || submitting}>
                {submitting ? <LoaderCircle size={15} className="task-spinning" /> : <Play size={15} />}
                {submitting ? copy.creatingTask : copy.createTask}
              </button>
            </div>
            {!model || !canRunTasks ? <p className="task-inline-note">{copy.taskNoModel}</p> : null}
          </form>

          {actionError && <div className="task-error" role="alert"><span>{actionError}</span><button type="button" aria-label={copy.taskRetry} onClick={() => setActionError(null)}><X size={14} /></button></div>}
          {taskError && <div className="task-error" role="alert"><span>{copy.taskApiError}</span><button type="button" onClick={retryTasks}>{copy.taskRetry}</button></div>}

          <div className="task-list-heading"><h2>{copy.taskHistory}</h2><span>{tasks.length}</span></div>
          <div className="task-list" aria-live="polite">
            {isLoading ? <div className="task-empty-state"><LoaderCircle size={17} className="task-spinning" /></div> : null}
            {!isLoading && tasks.length === 0 ? <div className="task-empty-state"><Activity size={18} /><p>{copy.taskEmpty}</p></div> : null}
            {tasks.map((task) => <TaskListItem
              key={task.task_id}
              task={task}
              active={selectedTaskId === task.task_id}
              locale={locale}
              statusLabel={statusLabel(task.status, copy)}
              onSelect={() => { setSelectedTaskId(task.task_id); setLiveTask(null) }}
            />)}
          </div>
        </div>

        <aside className="task-detail" aria-label={copy.taskSelect}>
          {selectedTask ? <>
            <div className="task-detail-heading">
              <div className={`task-status-icon ${selectedTask.status}`}>
                {selectedTask.status === 'completed' ? <CircleCheck size={17} /> : selectedTask.status === 'failed' || selectedTask.status === 'cancelled' ? <CircleX size={17} /> : <Activity size={17} />}
              </div>
              <div><span className="task-status-text">{statusLabel(selectedTask.status, copy)}</span><h2>{selectedTask.title}</h2></div>
              {['pending', 'running'].includes(selectedTask.status) ? <button className="task-cancel" type="button" onClick={() => void cancelTask(selectedTask.task_id)} aria-label={copy.taskCancel}><Square size={14} />{copy.taskCancel}</button> : null}
            </div>
            <div className="task-progress-label"><span>{copy.taskProgress}</span><b>{selectedTask.progress}%</b></div>
            <div className="task-progress-bar" role="progressbar" aria-label={copy.taskProgress} aria-valuemin={0} aria-valuemax={100} aria-valuenow={selectedTask.progress}><i style={{ width: `${selectedTask.progress}%` }} /></div>
            {selectedTask.error ? <div className="task-result task-result-error"><h3>{copy.taskError}</h3><p>{selectedTask.error}</p></div> : null}
            {selectedTask.result ? <div className="task-result"><h3>{copy.taskResult}</h3><p dir="auto">{selectedTask.result}</p></div> : null}
            <div className="task-log-heading"><h3>{copy.taskLogs}</h3><span>{detail?.logs.length ?? 0}</span></div>
            <ul className="task-log-list">
              {(detail?.logs ?? []).map((log) => <li key={log.log_id}><span className="task-log-dot" /><span>{log.message}</span><time>{formatDate(log.created_at, locale)}</time></li>)}
            </ul>
          </> : <div className="task-empty-state task-detail-empty"><Activity size={20} /><p>{copy.taskSelect}</p></div>}
        </aside>
      </div>
      <button className="task-return" type="button" onClick={onReturn}>{copy.returnToChat}</button>
    </section>
  )
}

function TaskListItem({
  task,
  active,
  locale,
  statusLabel: label,
  onSelect,
}: {
  task: TaskRecord
  active: boolean
  locale: Locale
  statusLabel: string
  onSelect: () => void
}) {
  return (
    <button type="button" className={`task-list-item ${active ? 'selected' : ''}`} onClick={onSelect}>
      <span className={`task-list-icon ${task.status}`}>
        {task.status === 'completed' ? <CircleCheck size={16} /> : task.status === 'failed' || task.status === 'cancelled' ? <CircleX size={16} /> : <Activity size={16} />}
      </span>
      <span className="task-list-info"><strong>{task.title}</strong><small>{label} · {formatDate(task.created_at, locale)}</small></span>
      {['pending', 'running'].includes(task.status) ? <span className="task-mini-progress">{task.progress}%</span> : null}
    </button>
  )
}

function statusLabel(status: TaskStatus, copy: TaskCenterCopy) {
  return {
    pending: copy.taskStatusPending,
    running: copy.taskStatusRunning,
    completed: copy.taskStatusCompleted,
    failed: copy.taskStatusFailed,
    cancelled: copy.taskStatusCancelled,
  }[status]
}

function formatDate(value: string, locale: Locale) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ''
  return new Intl.DateTimeFormat(locale === 'fa' ? 'fa-IR' : 'en-US', {
    dateStyle: 'short',
    timeStyle: 'short',
  }).format(date)
}
