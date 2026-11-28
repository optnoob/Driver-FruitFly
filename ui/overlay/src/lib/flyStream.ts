/**
 * Live stream client for the Python sim worker.
 *
 * Emits the same `ActivityFrame` shape the template's replay files use, so
 * `BrainScene` needs only its source swapped.
 *
 * One module-level socket, shared by every subscriber via
 * `useSyncExternalStore` — several panels call `useFlyStream()`, and each one
 * opening its own connection would multiply the worker's JPEG encoding work
 * for identical data.
 *
 * Hard rule, inherited from the template: when nothing is connected, `frame`
 * is `null`. We never synthesise activity to fill a gap.
 */

import { useSyncExternalStore } from 'react'

const DEFAULT_URL = 'ws://127.0.0.1:8766'
const RECONNECT_MS = [500, 1000, 2000, 4000, 8000] as const

/** What the template's BrainScene consumes. */
export interface ActivityFrame {
  /** Simulated milliseconds since the kernel was last reset. */
  t: number
  /** MaleCNS v1.0 body IDs. */
  bodyIds: number[]
  /** Per-ID activity in [0,1], normalised *within this frame*. */
  values: number[]
}

export interface Telemetry {
  rate_steer_left_hz: number
  rate_steer_right_hz: number
  rate_throttle_hz: number
  throttle: number
  steering: number
  speed: number
  envReward: number
  crashed: boolean
  aversiveActive: boolean
  collisions: number
  episodes: number
  actions: number
  realtimeFactor: number
  msPerStep: number
}

export interface Provenance {
  dataset: string
  license: string
  attribution: string
  nNeurons: number
  nEdges: number
  environment: string
  invented: Record<string, unknown>
}

export interface FlyFrame extends ActivityFrame {
  /** Absolute peak rate, in Hz, that `values: 1.0` corresponds to. */
  peakRateHz: number
  activeCells: number
  windowMs: number
  telemetry: Telemetry
  provenance: Provenance
  /** base64 JPEG of the HighwayEnv render, or null. */
  envFrame: string | null
}

export type Status = 'connecting' | 'live' | 'disconnected'

export interface FlyStream {
  frame: FlyFrame | null
  status: Status
  /** Frames dropped by the validator (malformed or out of order). */
  rejected: number
}

function isValidFrame(x: unknown): x is FlyFrame {
  if (typeof x !== 'object' || x === null) return false
  const f = x as Partial<FlyFrame>
  return (
    typeof f.t === 'number' &&
    Array.isArray(f.bodyIds) &&
    Array.isArray(f.values) &&
    f.bodyIds.length === f.values.length
  )
}

// --- shared store ---------------------------------------------------------

const listeners = new Set<() => void>()

// Replaced wholesale on every change, so the reference identity that
// useSyncExternalStore compares is stable between notifications.
let snapshot: FlyStream = { frame: null, status: 'connecting', rejected: 0 }

let socket: WebSocket | null = null
let retryTimer: ReturnType<typeof setTimeout> | undefined
let attempt = 0
let lastT = -Infinity
let url = DEFAULT_URL

function publish(next: Partial<FlyStream>): void {
  snapshot = { ...snapshot, ...next }
  listeners.forEach((l) => l())
}

function connect(): void {
  socket = new WebSocket(url)

  socket.onopen = () => {
    attempt = 0
    // A fresh connection may join a run already in progress, so the
    // monotonic-time check restarts here rather than rejecting every frame
    // until the next kernel reset.
    lastT = -Infinity
    publish({ status: 'live' })
  }

  socket.onmessage = (ev) => {
    let parsed: unknown
    try {
      parsed = JSON.parse(ev.data as string)
    } catch {
      publish({ rejected: snapshot.rejected + 1 })
      return
    }
    if (!isValidFrame(parsed)) {
      publish({ rejected: snapshot.rejected + 1 })
      return
    }
    // Same contract as the template's validator: timestamps must advance.
    if (parsed.t <= lastT) {
      publish({ rejected: snapshot.rejected + 1 })
      return
    }
    lastT = parsed.t
    publish({ frame: parsed })
  }

  socket.onclose = () => {
    socket = null
    publish({ status: 'disconnected' })
    if (listeners.size === 0) return // nobody is watching; stop retrying
    const delay = RECONNECT_MS[Math.min(attempt, RECONNECT_MS.length - 1)]
    attempt += 1
    retryTimer = setTimeout(connect, delay)
  }

  // onerror always precedes onclose, which already handles the retry.
  socket.onerror = () => socket?.close()
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  if (!socket && !retryTimer) {
    publish({ status: 'connecting' })
    connect()
  }
  return () => {
    listeners.delete(listener)
    // Tear down only when the last panel unmounts, so navigating between
    // views does not drop and re-open the socket.
    if (listeners.size === 0) {
      clearTimeout(retryTimer)
      retryTimer = undefined
      attempt = 0
      socket?.close()
      socket = null
    }
  }
}

const getSnapshot = (): FlyStream => snapshot

/** Subscribe to the shared live stream. Safe to call from any component. */
export function useFlyStream(): FlyStream {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot)
}

/** Point the stream at a different worker. Call before the first render. */
export function configureFlyStream(nextUrl: string): void {
  url = nextUrl
}

/** Narrow a live frame to exactly what the template's BrainScene wants. */
export function toActivityFrame(f: FlyFrame | null): ActivityFrame | null {
  return f && { t: f.t, bodyIds: f.bodyIds, values: f.values }
}
