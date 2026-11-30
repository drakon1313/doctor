'use client'

import { useState, type FormEvent } from 'react'
import useSWR from 'swr'
import { Check, CircleAlert, LoaderCircle, Pencil, Plus, RotateCw, ShieldCheck, Trash2, Wifi } from 'lucide-react'
import { DOCTOR_API_URL, fetchDoctorApi } from '@/lib/doctor-api'
import type { Locale, copy } from '@/lib/doctor-copy'

type ModelCenterLabels = (typeof copy)[Locale] & {
  modelCenter: string
  modelCenterIntro: string
  providers: string
  modelsHeading: string
  addProvider: string
  providerName: string
  providerId: string
  providerType: string
  endpoint: string
  apiKey: string
  saveProvider: string
  testConnection: string
  setActiveModel: string
  activeModelLabel: string
  noModelsFound: string
  credentialSafety: string
  providerSaved: string
  editProvider: string
  deleteProvider: string
  confirmDeleteProvider: string
}

type ProviderRecord = {
  provider_id: string
  provider_type: string
  display_name: string
  endpoint: string
  enabled: boolean
  connection_status: string
  requires_api_key: boolean
  credential_configured: boolean
  last_error?: string | null
}
type ModelRecord = {
  model_key: string
  provider_id: string
  model_id: string
  display_name: string
  capabilities: string[]
  available: boolean
  is_active: boolean
}
type ProviderDefinition = {
  provider_type: string
  display_name: string
  category: string
  default_endpoint: string
  requires_api_key: boolean
}
type ModelCenterData = {
  provider_types: ProviderDefinition[]
  providers: ProviderRecord[]
  models: ModelRecord[]
  active_model: ModelRecord | null
}

const fetcher = () => fetchDoctorApi<ModelCenterData>('/model-center')

export function ModelCenter({ labels, onReturn }: { labels: ModelCenterLabels; onReturn: () => void }) {
  const [providerType, setProviderType] = useState('ollama')
  const [providerId, setProviderId] = useState('ollama')
  const [providerName, setProviderName] = useState('Ollama')
  const [endpoint, setEndpoint] = useState('http://127.0.0.1:11434')
  const [apiKey, setApiKey] = useState('')
  const [editingProviderId, setEditingProviderId] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [feedback, setFeedback] = useState<{ kind: 'success' | 'error'; message: string } | null>(null)
  const { data, error, isLoading, mutate } = useSWR(`${DOCTOR_API_URL}/model-center`, fetcher, { revalidateOnFocus: true })
  const activeType = data?.provider_types.find((item) => item.provider_type === providerType)

  const updateProviderType = (value: string) => {
    const definition = data?.provider_types.find((item) => item.provider_type === value)
    setEditingProviderId(null)
    setProviderType(value)
    setProviderId(value)
    setProviderName(definition?.display_name ?? value)
    setEndpoint(definition?.default_endpoint ?? '')
    setApiKey('')
  }

  const saveProvider = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setBusy('save')
    setFeedback(null)
    try {
      const url = editingProviderId
        ? `${DOCTOR_API_URL}/providers/${encodeURIComponent(editingProviderId)}`
        : `${DOCTOR_API_URL}/providers`
      const response = await fetch(url, {
        method: editingProviderId ? 'PUT' : 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'omit',
        body: JSON.stringify({
          provider_id: providerId.trim(), provider_type: providerType,
          display_name: providerName.trim(), endpoint: endpoint.trim() || null,
          enabled: true, api_key: apiKey || null,
        }),
      })
      const payload = await response.json().catch(() => null)
      if (!response.ok) throw new Error(typeof payload?.detail === 'string' ? payload.detail : labels.backendError)
      setApiKey('')
      setEditingProviderId(null)
      setFeedback({ kind: 'success', message: labels.providerSaved })
      await mutate()
    } catch (cause) {
      setFeedback({ kind: 'error', message: cause instanceof Error ? cause.message : labels.backendError })
    } finally {
      setBusy(null)
    }
  }

  const editProvider = (provider: ProviderRecord) => {
    setEditingProviderId(provider.provider_id)
    setProviderType(provider.provider_type)
    setProviderId(provider.provider_id)
    setProviderName(provider.display_name)
    setEndpoint(provider.endpoint)
    setApiKey('')
  }

  const deleteProvider = async (provider: ProviderRecord) => {
    if (!window.confirm(labels.confirmDeleteProvider)) return
    setBusy(provider.provider_id)
    setFeedback(null)
    try {
      const response = await fetch(`${DOCTOR_API_URL}/providers/${encodeURIComponent(provider.provider_id)}`, {
        method: 'DELETE', credentials: 'omit',
      })
      if (!response.ok) {
        const payload = await response.json().catch(() => null)
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : labels.backendError)
      }
      if (editingProviderId === provider.provider_id) setEditingProviderId(null)
      setFeedback({ kind: 'success', message: `${provider.display_name}: ${labels.deleteProvider}` })
      await mutate()
    } catch (cause) {
      setFeedback({ kind: 'error', message: cause instanceof Error ? cause.message : labels.backendError })
    } finally {
      setBusy(null)
    }
  }

  const testProvider = async (id: string) => {
    setBusy(id)
    setFeedback(null)
    try {
      const response = await fetch(`${DOCTOR_API_URL}/providers/${encodeURIComponent(id)}/test`, { method: 'POST', credentials: 'omit' })
      const payload = await response.json().catch(() => null)
      if (!response.ok) throw new Error(typeof payload?.detail === 'string' ? payload.detail : labels.backendError)
      setFeedback({ kind: 'success', message: `${payload.provider.display_name}: ${labels.connected}` })
      await mutate()
    } catch (cause) {
      setFeedback({ kind: 'error', message: cause instanceof Error ? cause.message : labels.backendError })
      await mutate()
    } finally {
      setBusy(null)
    }
  }

  const activateModel = async (modelKey: string) => {
    setBusy(modelKey)
    setFeedback(null)
    try {
      const response = await fetch(`${DOCTOR_API_URL}/model-center/active`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'omit',
        body: JSON.stringify({ model_key: modelKey }),
      })
      const payload = await response.json().catch(() => null)
      if (!response.ok) throw new Error(typeof payload?.detail === 'string' ? payload.detail : labels.backendError)
      setFeedback({ kind: 'success', message: `${labels.activeModelLabel}: ${payload.model.display_name}` })
      await mutate()
    } catch (cause) {
      setFeedback({ kind: 'error', message: cause instanceof Error ? cause.message : labels.backendError })
    } finally {
      setBusy(null)
    }
  }

  return (
    <section className="task-center model-center" aria-labelledby="model-center-title">
      <div className="task-center-header">
        <div><span className="eyebrow">DOCTOR AI</span><h1 id="model-center-title">{labels.modelCenter}</h1><p>{labels.modelCenterIntro}</p></div>
        <button className="icon-button" type="button" aria-label={labels.taskRetry} onClick={() => void mutate()}><RotateCw size={16} /></button>
      </div>
      {feedback ? <div className={`task-error model-feedback ${feedback.kind}`} role={feedback.kind === 'error' ? 'alert' : 'status'}>
        {feedback.kind === 'success' ? <Check size={14} /> : <CircleAlert size={14} />}<span>{feedback.message}</span>
      </div> : null}
      {error ? <div className="task-error" role="alert">{labels.backendError}</div> : null}
      <div className="task-center-grid model-center-grid">
        <section className="task-center-main" aria-label={labels.providers}>
          <div className="task-list-heading"><h2>{labels.providers}</h2><span>{data?.providers.length ?? 0}</span></div>
          {isLoading ? <div className="task-empty-state"><LoaderCircle className="task-spinning" size={16} /></div> : null}
          <div className="model-provider-list">
            {(data?.providers ?? []).map((provider) => (
              <article className="model-provider" key={provider.provider_id}>
                <div className="model-provider-top"><span className={`model-provider-state ${provider.connection_status === 'connected' ? 'connected' : ''}`} />
                  <div><strong>{provider.display_name}</strong><small dir="ltr">{provider.provider_id} · {provider.connection_status}</small></div>
                  <div className="model-provider-actions">
                    <button type="button" className="model-test-button" disabled={busy !== null} onClick={() => void editProvider(provider)} aria-label={`${labels.editProvider}: ${provider.display_name}`}><Pencil size={12} />{labels.editProvider}</button>
                    <button type="button" className="model-test-button model-delete-button" disabled={busy !== null} onClick={() => void deleteProvider(provider)} aria-label={`${labels.deleteProvider}: ${provider.display_name}`}><Trash2 size={12} />{labels.deleteProvider}</button>
                    <button type="button" className="model-test-button" disabled={busy !== null} onClick={() => void testProvider(provider.provider_id)}>
                      {busy === provider.provider_id ? <LoaderCircle size={13} className="task-spinning" /> : <Wifi size={13} />}{labels.testConnection}
                    </button>
                  </div>
                </div>
                {provider.last_error ? <p className="model-provider-error">{provider.last_error}</p> : null}
              </article>
            ))}
            {!isLoading && !data?.providers.length ? <div className="task-empty-state"><p>{labels.noModelsFound}</p></div> : null}
          </div>
          <form className="model-provider-form" onSubmit={saveProvider}>
            <h3>{editingProviderId ? <Pencil size={14} /> : <Plus size={14} />}{editingProviderId ? labels.editProvider : labels.addProvider}</h3>
            <label>{labels.providerType}<select value={providerType} onChange={(event) => updateProviderType(event.target.value)}>
              {(data?.provider_types ?? []).map((item) => <option value={item.provider_type} key={item.provider_type}>{item.display_name}</option>)}
            </select></label>
            <div className="model-form-row">
              <label>{labels.providerId}<input required minLength={1} maxLength={63} pattern="[a-z0-9][a-z0-9-]{0,62}" value={providerId} onChange={(event) => setProviderId(event.target.value)} dir="ltr" disabled={Boolean(editingProviderId)} /></label>
              <label>{labels.providerName}<input required maxLength={100} value={providerName} onChange={(event) => setProviderName(event.target.value)} /></label>
            </div>
            <label>{labels.endpoint}<input required maxLength={2000} value={endpoint} onChange={(event) => setEndpoint(event.target.value)} dir="ltr" autoComplete="url" /></label>
            {activeType?.requires_api_key ? <label>{labels.apiKey}<input type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)} autoComplete="new-password" maxLength={4096} /></label> : null}
            <p className="model-key-note"><ShieldCheck size={13} />{labels.credentialSafety}</p>
            <button className="task-submit" type="submit" disabled={busy !== null}>{busy === 'save' ? <LoaderCircle size={14} className="task-spinning" /> : <Plus size={14} />}{labels.saveProvider}</button>
          </form>
        </section>
        <section className="task-detail model-list-panel" aria-label={labels.modelsHeading}>
          <div className="task-list-heading"><h2>{labels.modelsHeading}</h2><span>{data?.models.length ?? 0}</span></div>
          <div className="model-catalog">
            {(data?.models ?? []).map((model) => (
              <article className={`model-catalog-item ${model.is_active ? 'is-active' : ''}`} key={model.model_key}>
                <div className="model-catalog-title"><strong dir="ltr">{model.display_name}</strong>{model.is_active ? <span>{labels.activeModelLabel}</span> : null}</div>
                <small>{data?.providers.find((item) => item.provider_id === model.provider_id)?.display_name ?? model.provider_id}</small>
                <div className="model-capabilities">{model.capabilities.map((capability) => <span key={capability}>{capability}</span>)}</div>
                <button type="button" className="task-submit" disabled={!model.available || model.is_active || busy !== null} onClick={() => void activateModel(model.model_key)}>
                  {busy === model.model_key ? <LoaderCircle size={13} className="task-spinning" /> : <Check size={13} />}{labels.setActiveModel}
                </button>
              </article>
            ))}
            {!data?.models.length && !isLoading ? <div className="task-empty-state model-empty"><Wifi size={17} /><p>{labels.noModelsFound}</p></div> : null}
          </div>
        </section>
      </div>
      <button className="task-return" type="button" onClick={onReturn}>{labels.returnToChat}</button>
    </section>
  )
}
