import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiError, api, streamAgentMessage } from './api'

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('api client', () => {
  it('requests the dataset list', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue({ ok: true, json: () => Promise.resolve([{ dataset_id: 'x' }]) })
    vi.stubGlobal('fetch', fetchMock)
    await expect(api.listDatasets()).resolves.toEqual([{ dataset_id: 'x' }])
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining('/api/v1/datasets'),
      expect.objectContaining({ headers: { 'Content-Type': 'application/json' } }),
    )
  })

  it('surfaces the backend error detail as an ApiError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 404,
        json: () => Promise.resolve({ detail: 'unknown dataset: x' }),
      }),
    )
    await expect(api.getDataset('x')).rejects.toMatchObject({
      name: 'ApiError',
      status: 404,
      message: 'unknown dataset: x',
    })
    await expect(api.getDataset('x')).rejects.toBeInstanceOf(ApiError)
  })
})

describe('agent stream', () => {
  it('parses SSE events split across network chunks', async () => {
    const encoder = new TextEncoder()
    const payload =
      'data: {"event":"token","data":{"text":"hi"}}\n\n' +
      'data: {"event":"tool_call","data":{"call_id":"c1","name":"list_datasets","arguments":"{}","ok":true}}\n\n'
    const cut = payload.indexOf('"text"')
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(payload.slice(0, cut)))
        controller.enqueue(encoder.encode(payload.slice(cut)))
        controller.close()
      },
    })
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, body }))
    const events: string[] = []
    await streamAgentMessage('agt_1', 'hello', (event) => events.push(event.event))
    expect(events).toEqual(['token', 'tool_call'])
  })

  it('throws ApiError when the stream request fails', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 404,
        json: () => Promise.resolve({ detail: 'unknown agent session' }),
      }),
    )
    await expect(streamAgentMessage('x', 'hi', () => {})).rejects.toMatchObject({
      status: 404,
      message: 'unknown agent session',
    })
  })
})
