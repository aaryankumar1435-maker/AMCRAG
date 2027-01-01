import type { Turn } from "./Answer";

export interface Chat {
  id: string;
  title: string;
  turns: Turn[];
}

const KEY = "amcrag.chats";
const MOST_CHATS = 30;

export const newId = (): string => crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;

/** Chats are kept in this browser only. The server doesn't store questions or answers. */
export function loadChats(): Chat[] {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

export function saveChats(chats: Chat[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(chats.slice(0, MOST_CHATS)));
  } catch {
    // Storage is full or blocked. The chats still work until the page is closed.
  }
}
