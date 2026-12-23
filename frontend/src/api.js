const KEY = 'answer-desk-workspace'

function newId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

// A private random id, so visitors never see each other's documents.
function loadWorkspace() {
  try {
    const id = localStorage.getItem(KEY) || newId()
    localStorage.setItem(KEY, id)
    return id
  } catch {
    return newId()
  }
}
const workspace = loadWorkspace()

const LOST = 'The server cannot be reached. Check that the backend is running.'

async function send(path, options = {}) {
  let response
  try {
    response = await fetch(`/api${path}`, {
      ...options,
      headers: { 'X-Workspace': workspace, ...options.headers },
    })
  } catch {
    throw new Error(LOST)
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Something went wrong. Please try again.')
  }
  return response
}

async function request(path, options = {}) {
  const response = await send(path, options)
  if (response.status === 204) return null
  return options.blob ? response.blob() : response.json()
}

export const getStatus = () => request('/status')
export const getDocuments = () => request('/documents')
export const deleteDocument = (id) => request(`/documents/${id}`, { method: 'DELETE' })
export const getPicture = (id) => request(`/pictures/${id}`, { blob: true })
export function uploadDocument(file) {
  const body = new FormData()
  body.append('file', file)
  return request('/documents', { method: 'POST', body })
}

// The server sends one JSON event per line while it works. onEvent gets the "step" and "text" events.
export async function askQuestion(question, documentIds, history, onEvent) {
  const response = await send('/ask/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, document_ids: documentIds, history }),
  })
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let waiting = ''
  while (true) {
    const { done, value } = await reader.read().catch(() => ({ done: true }))
    if (done) throw new Error(LOST) // the last event never came
    const lines = (waiting + decoder.decode(value, { stream: true })).split('\n')
    waiting = lines.pop() // this line is not complete yet
    for (const line of lines) {
      const event = JSON.parse(line)
      if (event.type === 'done') return event.result
      if (event.type === 'error') throw new Error(event.text)
      onEvent(event)
    }
  }
}
