import type { SubagentStatus } from '@hermes/shared/gateway-events'
import type { SubagentListResponse } from '@hermes/shared/gateway-types'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useMemo } from 'react'

import type { SubagentProgress } from '../types.js'

import { useTurnSelector } from './turnStore.js'
import { $uiState } from './uiStore.js'

// Session-local presentation only; never persisted to config.
export const $agentDockCollapsed = atom(false)

const EMPTY: SubagentListResponse = { subagents: [], delegations: [] }
export const $agentSnapshot = atom<{ sid: string | null; data: SubagentListResponse }>({ sid: null, data: EMPTY })

export function applyAgentSnapshot(sid: string | null, data: SubagentListResponse = EMPTY) {
  const previous = $agentSnapshot.get()

  if (previous.sid !== sid || JSON.stringify(previous.data) !== JSON.stringify(data)) {
    $agentSnapshot.set({ sid, data })
  }
}

export function mergeAgentRoster(events: SubagentProgress[], data: SubagentListResponse): SubagentProgress[] {
  const merged = new Map(events.map(s => [s.id, s]))

  for (const [index, s] of data.subagents.entries()) {
    const previous = merged.get(s.subagent_id)
    const snapshotStatus = (s.status as SubagentStatus | null) ?? 'running'
    merged.set(s.subagent_id, {
      depth: s.depth ?? 0,
      index,
      parentId: s.parent_id ?? null,
      notes: [],
      thinking: [],
      taskCount: 1,
      ...previous,
      id: s.subagent_id,
      goal: s.goal || previous?.goal || 'Starting agent',
      delegationId: s.delegation_id ?? previous?.delegationId,
      model: s.model ?? previous?.model,
      startedAt: s.started_at != null ? s.started_at * 1000 : previous?.startedAt,
      // Snapshot replies may predate progress/completion events already rendered.
      // With no live event row, trust the registry status: external/background
      // dispatches outlive the turn and their completion only exists here.
      status: previous && previous.status !== 'queued' ? previous.status : snapshotStatus,
      toolCount: Math.max(s.tool_count ?? 0, previous?.toolCount ?? 0),
      // The snapshot carries the long history (up to 50) for background
      // dispatches whose live events ended with the spawning turn. Fall back to
      // the live rows only while the snapshot has not caught up yet — a stale
      // snapshot listing FEWER tools than the live rows must not hide them.
      tools: (() => {
        const snapshotTools = s.tools ?? []
        const snapshotCount = Math.max(s.tool_count ?? 0, snapshotTools.length)
        if (previous && (previous.tools.length > snapshotTools.length || previous.toolCount > snapshotCount)) {
          return previous.tools
        }
        if (snapshotTools.length) {
          return snapshotTools
        }
        if (previous?.tools.length) {
          return previous.tools
        }
        return s.last_tool ? [s.last_tool] : []
      })()
    })
  }

  // Async records are completion units, not agents. Independent completions can
  // give them different IDs from the actual children; never invent extra rows.

  return [...merged.values()]
}

export function useAgentRoster() {
  const events = useTurnSelector(s => s.subagents)
  const snapshot = useStore($agentSnapshot)
  const { sid } = useStore($uiState)

  return useMemo(() => mergeAgentRoster(events, snapshot.sid === sid ? snapshot.data : EMPTY), [events, snapshot, sid])
}
