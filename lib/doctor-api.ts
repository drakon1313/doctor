export const DOCTOR_API_URL = (
  process.env.NEXT_PUBLIC_DOCTOR_AI_API_URL ?? '/api/backend'
).replace(/\/+$/, '')

export type ModelInfo = {
  name: string
  size: number
  modified_at: string | null
}

export type BackendHealth = {
  ok: boolean
  ollama: 'connected' | 'disconnected'
}

export type ChatMessage = {
  role: 'user' | 'assistant'
  content: string
}

export type StreamChatRequest = {
  model: string
  provider_id?: string
  message: string
  history: ChatMessage[]
  system_prompt?: string
  options?: {
    temperature?: number
    num_ctx?: number
    num_predict?: number
  }
}

export async function fetchDoctorApi<T>(path: string): Promise<T> {
  const response = await fetch(`${DOCTOR_API_URL}${path.startsWith('/') ? path : `/${path}`}`, {
    cache: 'no-store',
    credentials: 'omit',
  })
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = typeof payload?.detail === 'string' ? payload.detail : `Request failed (${response.status})`
    throw new Error(detail)
  }
  return payload as T
}

export async function streamDoctorChat(
  request: StreamChatRequest,
  onToken: (token: string) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${DOCTOR_API_URL}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'omit',
    body: JSON.stringify(request),
    signal,
  })

  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    const detail = typeof payload?.detail === 'string' ? payload.detail : `Request failed (${response.status})`
    throw new Error(detail)
  }
  if (!response.body) throw new Error('The backend did not return a streaming response.')

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let completed = false

  const dispatchFrame = (frame: string) => {
    const data = frame
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
      .join('\n')
    if (!data) return

    const event = JSON.parse(data) as { type?: string; text?: string; message?: string }
    if (event.type === 'token' && typeof event.text === 'string') onToken(event.text)
    if (event.type === 'error') throw new Error(event.message || 'The model could not complete this request.')
    if (event.type === 'done') completed = true
  }

  try {
    while (!completed) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      const frames = buffer.split(/\r?\n\r?\n/)
      buffer = frames.pop() ?? ''
      for (const frame of frames) dispatchFrame(frame)
      if (done) break
    }
    if (buffer.trim()) dispatchFrame(buffer)
  } catch (error) {
    await reader.cancel().catch(() => undefined)
    throw error
  } finally {
    reader.releaseLock()
  }

  if (!completed) throw new Error('The model stream ended unexpectedly.')
}
