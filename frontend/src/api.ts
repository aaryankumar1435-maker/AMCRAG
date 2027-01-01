export interface Doc {
  id: string;
  name: string;
  size_bytes: number;
  status: "queued" | "processing" | "ready" | "failed";
  progress: string | null;
  page_count: number;
  warning: string | null;
  error: string | null;
  already_uploaded?: boolean;
}

export interface Source {
  number: number;
  document_id: string;
  document_name: string;
  page: number;
  text: string;
  from_image: boolean;
  relevance: number | null;
}

export interface Health {
  search: "loading" | "ready" | "failed";
  model: string;
  model_problem: string | null;
  accepts: string[];
  max_upload_mb: number;
}

export type AnswerEvent =
  | { type: "evidence"; verdict: "correct" | "ambiguous" | "incorrect" | "overview"; searches: string[]; sources: Source[] }
  | { type: "token"; text: string }
  | {
      type: "done";
      mode: "written" | "passages" | "no_evidence";
      notice: string | null;
      seconds: { search: number; writing: number };
    }
  | { type: "error"; message: string };

const OFFLINE = "Can't reach the server. Check that it's running, then try again.";

async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new Error(OFFLINE);
  }
  if (response.ok) return response;
  const body = await response.json().catch(() => null);
  // The dev proxy answers 500 with no JSON body when the Python server is down.
  throw new Error(typeof body?.detail === "string" ? body.detail : OFFLINE);
}

export const getHealth = async (): Promise<Health> => (await request("/api/health")).json();

export const getDocuments = async (): Promise<Doc[]> => (await request("/api/documents")).json();

export async function uploadDocument(file: File): Promise<Doc> {
  const body = new FormData();
  body.append("file", file);
  return (await request("/api/documents", { method: "POST", body })).json();
}

export const deleteDocument = (id: string) => request(`/api/documents/${id}`, { method: "DELETE" });

export const pageImage = (source: Source) => `/api/documents/${source.document_id}/pages/${source.page}`;

export const firstPage = (documentId: string) => `/api/documents/${documentId}/pages/1`;

/** Asks about the given documents, or about all of them if the list is empty. */
export async function* ask(
  question: string,
  documentIds: string[],
  signal: AbortSignal,
): AsyncGenerator<AnswerEvent> {
  const response = await request("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, document_ids: documentIds }),
    signal,
  });
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    const messages = buffer.split("\n\n");
    buffer = messages.pop()!;
    for (const message of messages) yield JSON.parse(message.slice("data: ".length));
  }
}
