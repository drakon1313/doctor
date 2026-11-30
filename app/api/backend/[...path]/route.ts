import { NextRequest } from 'next/server'

export const dynamic = 'force-dynamic'
export const runtime = 'nodejs'

const localApiUrl = (process.env.DOCTOR_AI_LOCAL_API_URL ?? 'http://127.0.0.1:8765').replace(/\/+$/, '')
const allowedEndpoints = new Set([
  'health', 'models', 'chat', 'chat/stream', 'conversations', 'memories', 'database/backup',
  'providers', 'providers/types', 'model-center', 'model-center/active', 'model-center/models/options',
  'agents', 'tasks',
])
const uuidPattern = '[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'
const providerIdPattern = '[a-z0-9][a-z0-9-]{0,62}'
const resourceEndpoints = [
  new RegExp(`^conversations/${uuidPattern}$`),
  new RegExp(`^conversations/${uuidPattern}/messages$`),
  new RegExp(`^memories/${uuidPattern}$`),
  new RegExp(`^providers/${providerIdPattern}(?:/test)?$`),
  new RegExp(`^agents/${providerIdPattern}$`),
  new RegExp(`^tasks/${uuidPattern}(?:/cancel|/events)?$`),
  /^model-center\/routes\/[a-z_]{1,40}$/,
]

type RouteContext = { params: Promise<{ path: string[] }> }

async function forward(request: NextRequest, context: RouteContext) {
  const { path } = await context.params
  const endpoint = path.join('/')
  if (!allowedEndpoints.has(endpoint) && !resourceEndpoints.some((pattern) => pattern.test(endpoint))) {
    return Response.json({ detail: 'Endpoint not available.' }, { status: 404 })
  }

  try {
    const body = request.method === 'POST' || request.method === 'PUT' ? await request.text() : undefined
    const requestHeaders = new Headers()
    if (body !== undefined) requestHeaders.set('Content-Type', 'application/json')
    const lastEventId = request.headers.get('last-event-id')
    if (lastEventId) requestHeaders.set('last-event-id', lastEventId)
    const upstream = await fetch(`${localApiUrl}/api/${endpoint}`, {
      method: request.method,
      headers: requestHeaders,
      body,
      cache: 'no-store',
      signal: request.signal,
    })
    const responseHeaders = new Headers()
    for (const name of ['content-type', 'content-disposition', 'cache-control', 'x-accel-buffering']) {
      const value = upstream.headers.get(name)
      if (value) responseHeaders.set(name, value)
    }
    return new Response(upstream.body, { status: upstream.status, headers: responseHeaders })
  } catch {
    return Response.json(
      { detail: 'The local AI backend is unavailable. Start the DOCTOR AI desktop service and retry.' },
      { status: 503 },
    )
  }
}

export async function GET(request: NextRequest, context: RouteContext) {
  return forward(request, context)
}

export async function POST(request: NextRequest, context: RouteContext) {
  return forward(request, context)
}

export async function PUT(request: NextRequest, context: RouteContext) {
  return forward(request, context)
}

export async function DELETE(request: NextRequest, context: RouteContext) {
  return forward(request, context)
}
