import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { createPortal } from 'react-dom'

import type { AgentMessage, AgentSession, AgentStreamEvent, AgentToolCall } from '../lib/api'
import { agentApi } from '../lib/api'
import { Icon } from './Icon'
import { Markdown } from './Markdown'

const SESSION_KEY = 'evoprobe.agent.session'

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function AgentChat() {
  const [sessionId, setSessionId] = useState<string | null>(() =>
    localStorage.getItem(SESSION_KEY),
  )
  const [sessions, setSessions] = useState<AgentSession[]>([])
  const [messages, setMessages] = useState<AgentMessage[]>([])
  const [toolCalls, setToolCalls] = useState<AgentToolCall[]>([])
  const [streamingText, setStreamingText] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [draft, setDraft] = useState('')
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [maximized, setMaximized] = useState(false)
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const log = logRef.current
    if (log) {
      log.scrollLeft = 0
      log.scrollTop = log.scrollHeight
    }
  }, [messages, streamingText, pending])

  const refreshSessions = useCallback(async () => {
    try {
      setSessions(await agentApi.listSessions())
    } catch {
      // History is a convenience; failures surface through the chat error line.
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    agentApi
      .listSessions()
      .then((history) => {
        if (!cancelled) setSessions(history)
      })
      .catch(() => {
        // History is a convenience; failures surface through the chat error line.
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    async function loadSession() {
      try {
        if (!sessionId) return
        const detail = await agentApi.getSession(sessionId)
        if (!cancelled) setMessages(detail.messages)
      } catch (err) {
        if (!cancelled) setError(errorMessage(err))
      }
    }
    void loadSession()
    return () => {
      cancelled = true
    }
  }, [sessionId])

  async function startNewSession() {
    try {
      const session = await agentApi.createSession()
      localStorage.setItem(SESSION_KEY, session.session_id)
      setMessages([])
      setToolCalls([])
      setStreamingText('')
      setError(null)
      setSessionId(session.session_id)
      setDrawerOpen(false)
      await refreshSessions()
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  function selectSession(id: string) {
    if (!id || id === sessionId) {
      setDrawerOpen(false)
      return
    }
    localStorage.setItem(SESSION_KEY, id)
    setMessages([])
    setToolCalls([])
    setStreamingText('')
    setError(null)
    setSessionId(id)
    setDrawerOpen(false)
  }

  async function removeSession(id: string) {
    try {
      await agentApi.deleteSession(id)
      const history = await agentApi.listSessions()
      setSessions(history)
      if (id === sessionId) {
        if (history[0]) {
          selectSession(history[0].session_id)
        } else {
          await startNewSession()
        }
      }
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  async function send(event: FormEvent) {
    event.preventDefault()
    const content = draft.trim()
    if (!sessionId || pending || !content) return
    setDraft('')
    setPending(true)
    setError(null)
    setStreamingText('')
    setToolCalls([])
    setMessages((current) => [
      ...current,
      {
        message_id: `local-${Date.now()}`,
        role: 'user',
        content,
        tool_calls: [],
        created_at: new Date().toISOString(),
      },
    ])
    let text = ''
    try {
      await agentApi.streamMessage(sessionId, content, (streamEvent: AgentStreamEvent) => {
        if (streamEvent.event === 'token') {
          text += streamEvent.data.text
          setStreamingText(text)
        } else if (streamEvent.event === 'tool_call') {
          setToolCalls((current) => [
            ...current,
            {
              call_id: streamEvent.data.call_id,
              name: streamEvent.data.name,
              arguments: streamEvent.data.arguments,
              result: '',
              ok: streamEvent.data.ok,
            },
          ])
        } else {
          setError(streamEvent.data.message)
        }
      })
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setPending(false)
      setStreamingText('')
      setToolCalls([])
      const detail = await agentApi.getSession(sessionId).catch(() => null)
      if (detail) setMessages(detail.messages)
      await refreshSessions()
    }
  }

  const content = (
    <section
      className={`chat${maximized ? ' chat--maximized' : ''}`}
      aria-label="Research agent"
    >
      <div className="chat__header">
        <div className="agent-brand">
          <span className="agent-brand__mark" aria-hidden="true">
            <Icon name="spark" />
          </span>
          <span className="agent-brand__name">EvoAgent</span>
        </div>
        <div className="chat__actions">
          <button
            type="button"
            className="chat__icon"
            aria-label="Chat history"
            title="History"
            aria-expanded={drawerOpen}
            aria-controls="agent-history-drawer"
            onClick={() => setDrawerOpen(true)}
          >
            <Icon name="history" />
          </button>
          <button
            type="button"
            className="chat__icon"
            aria-label="New chat"
            title="New chat"
            onClick={() => void startNewSession()}
            disabled={pending}
          >
            <Icon name="plus" />
          </button>
          <button
            type="button"
            className="chat__icon"
            aria-label={maximized ? 'Restore chat' : 'Maximize chat'}
            title={maximized ? 'Restore' : 'Maximize'}
            onClick={() => setMaximized((current) => !current)}
          >
            <Icon name={maximized ? 'minimize' : 'maximize'} />
          </button>
        </div>
      </div>

      {drawerOpen && (
        <button
          type="button"
          className="chat-drawer__backdrop"
          aria-label="Close history"
          onClick={() => setDrawerOpen(false)}
        />
      )}
      <aside
        id="agent-history-drawer"
        className={`chat-drawer${drawerOpen ? ' is-open' : ''}`}
        aria-label="Chat history"
        aria-hidden={!drawerOpen}
      >
        <div className="chat-drawer__head">
          <span>History</span>
          <button
            type="button"
            className="chat-drawer__close"
            onClick={() => setDrawerOpen(false)}
            aria-label="Close history"
          >
            ✕
          </button>
        </div>
        <ul className="chat-drawer__list">
          {sessions.length === 0 && <li className="chat-drawer__empty">No past chats yet.</li>}
          {sessions.map((session) => (
            <li key={session.session_id}>
              <div className="chat-drawer__row">
                <button
                  type="button"
                  className={`chat-drawer__item${session.session_id === sessionId ? ' is-active' : ''}`}
                  onClick={() => selectSession(session.session_id)}
                >
                  <span className="chat-drawer__title">{session.title}</span>
                  <span className="chat-drawer__meta">
                    {session.message_count} messages ·{' '}
                    {new Date(session.updated_at).toLocaleDateString()}
                  </span>
                </button>
                <button
                  type="button"
                  className="chat-drawer__delete"
                  aria-label={`Delete ${session.title}`}
                  title="Delete chat"
                  onClick={() => void removeSession(session.session_id)}
                >
                  <Icon name="trash" />
                </button>
              </div>
            </li>
          ))}
        </ul>
      </aside>

      <div className="chat__log" aria-live="polite" ref={logRef}>
        <div className="chat__log-inner">
          {messages.map((message) => (
          <article
            key={message.message_id}
            className={`chat__message chat__message--${message.role}`}
          >
            {message.role === 'assistant' ? (
              <Markdown text={message.content} />
            ) : (
              <p className="chat__content">{message.content}</p>
            )}
            {message.tool_calls.length > 0 && (
              <div className="chat__tools">
                {message.tool_calls.map((call) => (
                  <span
                    key={call.call_id}
                    className={`chat__tool${call.ok ? '' : ' chat__tool--failed'}`}
                  >
                    {call.name} {call.ok ? '✓' : '✕'}
                  </span>
                ))}
              </div>
            )}
          </article>
        ))}
        {pending && (
          <article className="chat__message chat__message--assistant">
            {streamingText ? <Markdown text={streamingText} /> : <p className="chat__content">…</p>}
            {toolCalls.length > 0 && (
              <div className="chat__tools">
                {toolCalls.map((call) => (
                  <span key={call.call_id} className="chat__tool">
                    {call.name} {call.ok ? '✓' : '✕'}
                  </span>
                ))}
              </div>
            )}
          </article>
        )}
        </div>
      </div>

      {error && <p className="chat__error">{error}</p>}

      <form className="chat__composer" onSubmit={(event) => void send(event)}>
        <input
          className="chat__input"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="Ask EvoProbe…"
          aria-label="Message"
          maxLength={20000}
          disabled={pending || !sessionId}
        />
        <button
          type="submit"
          className="chat__send"
          aria-label="Send message"
          disabled={pending || !sessionId || !draft.trim()}
        >
          <Icon name="arrowRight" />
        </button>
      </form>
    </section>
  )
  return maximized ? createPortal(content, document.body) : content
}
