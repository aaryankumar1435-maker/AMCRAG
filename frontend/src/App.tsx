import { useCallback, useEffect, useRef, useState } from "react";
import { Answer, type Turn } from "./Answer";
import * as api from "./api";
import { loadChats, newId, saveChats, type Chat } from "./chats";
import { Composer, type Upload } from "./Composer";
import { isBusy, pastedFiles } from "./files";
import { Icon } from "./icons";
import { Sidebar } from "./Sidebar";

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
const sameFiles = (a?: Turn, b?: Turn) => a?.files.map((f) => f.id).join() === b?.files.map((f) => f.id).join();

export function App() {
  const [documents, setDocuments] = useState<api.Doc[] | null>(null);
  const [health, setHealth] = useState<api.Health | null>(null);
  const [offline, setOffline] = useState<string | null>(null);
  const [uploading, setUploading] = useState<Upload[]>([]);
  const [previews, setPreviews] = useState<Record<string, string>>({});
  const [problems, setProblems] = useState<string[]>([]);
  const [dragging, setDragging] = useState(false);
  const [menu, setMenu] = useState(false);
  const [chats, setChats] = useState<Chat[]>(loadChats);
  const [chatId, setChatId] = useState(newId);
  // The files to ask about. Empty means all of them.
  const [selected, setSelected] = useState<string[]>([]);
  const [draft, setDraft] = useState("");
  const [open, setOpen] = useState<api.Source | null>(null);
  const [busy, setBusy] = useState(false);
  const running = useRef<AbortController | null>(null);
  const latest = useRef<api.Doc[]>([]); // For code that waits while the list changes
  const thread = useRef<HTMLDivElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [docs, state] = await Promise.all([api.getDocuments(), api.getHealth()]);
      latest.current = docs;
      setDocuments(docs);
      setHealth(state);
      setOffline(null);
    } catch (error) {
      setOffline(message(error));
    }
  }, []);

  // Check often while something is changing, and rarely otherwise.
  const unsettled = documents?.some(isBusy) || offline !== null || health?.search !== "ready";
  useEffect(() => {
    void refresh();
    const timer = setInterval(refresh, unsettled ? 1500 : 20000);
    return () => clearInterval(timer);
  }, [refresh, unsettled]);

  useEffect(() => {
    if (!busy) saveChats(chats);
  }, [chats, busy]);

  const turns = chats.find((c) => c.id === chatId)?.turns ?? [];
  const ready = documents?.filter((d) => d.status === "ready") ?? [];
  const attached = selected.flatMap((id) => documents?.find((d) => d.id === id) ?? []);
  const askable = attached.length > 0 ? attached.some((d) => d.status !== "failed") : ready.length > 0;

  const upload = useCallback(
    async (files: File[]) => {
      if (files.length === 0) return;
      setProblems([]);
      const batch = files.map((file) => ({
        file,
        key: newId(),
        name: file.name,
        preview: file.type.startsWith("image/") ? URL.createObjectURL(file) : undefined,
      }));
      setUploading((all) => [...all, ...batch]);
      for (const { file, key, preview } of batch) {
        try {
          const { id } = await api.uploadDocument(file);
          if (preview) setPreviews((all) => ({ ...all, [id]: preview }));
          await refresh();
          setSelected((ids) => (ids.includes(id) ? ids : [...ids, id]));
        } catch (error) {
          setProblems((list) => [...list, `${file.name}: ${message(error)}`]);
        }
        setUploading((all) => all.filter((u) => u.key !== key));
      }
    },
    [refresh],
  );

  // Files can be pasted or dropped anywhere on the page.
  useEffect(() => {
    let depth = 0; // dragenter and dragleave also fire for every child element.
    const hasFiles = (event: DragEvent) => event.dataTransfer?.types.includes("Files");
    const paste = (event: ClipboardEvent) => {
      const files = pastedFiles(event.clipboardData);
      if (files.length === 0) return;
      event.preventDefault();
      void upload(files);
    };
    const enter = (event: DragEvent) => {
      if (hasFiles(event)) setDragging(++depth > 0);
    };
    const leave = (event: DragEvent) => {
      if (hasFiles(event)) setDragging(--depth > 0);
    };
    const over = (event: DragEvent) => {
      if (hasFiles(event)) event.preventDefault();
    };
    const drop = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth = 0;
      setDragging(false);
      void upload([...event.dataTransfer!.files]);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpen(null);
      setMenu(false);
    };
    window.addEventListener("paste", paste);
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragleave", leave);
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    window.addEventListener("keydown", escape);
    return () => {
      window.removeEventListener("paste", paste);
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("dragover", over);
      window.removeEventListener("drop", drop);
      window.removeEventListener("keydown", escape);
    };
  }, [upload]);

  const remove = async (document: api.Doc) => {
    if (!window.confirm(`Delete ${document.name} from your files?`)) return;
    try {
      await api.deleteDocument(document.id);
      setSelected((ids) => ids.filter((id) => id !== document.id));
      if (open?.document_id === document.id) setOpen(null);
    } catch (error) {
      setProblems([message(error)]);
    }
    await refresh();
  };

  const goTo = (chat?: Chat) => {
    running.current?.abort();
    setChatId(chat?.id ?? newId());
    setSelected(chat?.turns.at(-1)?.files.map((f) => f.id) ?? []);
    setOpen(null);
    setMenu(false);
  };

  const removeChat = (chat: Chat) => {
    if (!window.confirm(`Delete this chat?\n\n${chat.title}`)) return;
    if (chat.id === chatId) goTo();
    setChats((all) => all.filter((c) => c.id !== chat.id));
  };

  const toggle = (document: api.Doc) =>
    setSelected((ids) => (ids.includes(document.id) ? ids.filter((id) => id !== document.id) : [...ids, document.id]));

  /** Wait until the files have been read. Returns the ones that can be searched. */
  const whenRead = async (ids: string[], signal: AbortSignal) => {
    const files = () => latest.current.filter((d) => ids.includes(d.id));
    while (files().some(isBusy)) {
      await new Promise((done) => setTimeout(done, 300));
      signal.throwIfAborted();
    }
    const usable = files().filter((d) => d.status === "ready");
    if (ids.length > 0 && usable.length === 0) {
      throw new Error(files()[0]?.error ?? "That file is no longer in your library. Add it again to ask about it.");
    }
    return usable.map((d) => d.id);
  };

  const canSend = !busy && uploading.length === 0 && askable;
  const ask = async (text: string) => {
    const question = text.trim();
    if (!question || !canSend) return;
    const files = attached.filter((d) => d.status !== "failed").map(({ id, name }) => ({ id, name }));
    const turn: Turn = { id: newId(), question, files, text: "", state: attached.some(isBusy) ? "reading" : "searching" };
    const update = (change: (turn: Turn) => Partial<Turn>) =>
      setChats((all) =>
        all.map((c) =>
          c.id === chatId ? { ...c, turns: c.turns.map((t) => (t.id === turn.id ? { ...t, ...change(t) } : t)) } : c,
        ),
      );

    setChats((all) => {
      const chat = all.find((c) => c.id === chatId) ?? { id: chatId, title: question, turns: [] };
      return [{ ...chat, turns: [...chat.turns, turn] }, ...all.filter((c) => c.id !== chatId)];
    });
    setDraft("");
    setOpen(null);
    setBusy(true);
    const controller = (running.current = new AbortController());
    // Put the new question at the top, leaving room below for the answer to appear.
    requestAnimationFrame(() => thread.current?.querySelector(".turn:last-child")?.scrollIntoView());
    try {
      const ids = await whenRead(files.map((f) => f.id), controller.signal);
      update(() => ({ state: "searching" }));
      let finished = false;
      for await (const step of api.ask(question, ids, controller.signal)) {
        if (step.type === "evidence") update(() => ({ evidence: step, state: "writing" }));
        else if (step.type === "token") update((t) => ({ text: t.text + step.text }));
        else if (step.type === "error") throw new Error(step.message);
        else {
          finished = true;
          update(() => ({ done: step, state: "finished" }));
        }
      }
      if (!finished) throw new Error("The connection dropped before the answer was finished. Ask again.");
    } catch (error) {
      if (controller.signal.aborted) update(() => ({ state: "stopped" }));
      else update(() => ({ state: "failed", error: message(error) }));
    } finally {
      // Opening another chat stops this question, and a new one may already be running there.
      if (running.current === controller) setBusy(false);
    }
  };

  const it = attached.length === 1 || (attached.length === 0 && ready.length === 1) ? "this document" : "these documents";
  const suggestions = askable ? [`Summarize ${it}`, `What are the key points of ${it}?`] : [];
  const empty = turns.length === 0;

  return (
    <div className={open ? "app with-page" : "app"}>
      <Sidebar
        open={menu}
        chats={chats}
        chatId={chatId}
        documents={documents}
        selected={selected}
        onNewChat={() => goTo()}
        onOpenChat={goTo}
        onRemoveChat={removeChat}
        onAdd={() => picker.current?.click()}
        onToggle={toggle}
        onRemove={remove}
        onClose={() => setMenu(false)}
      />
      <input
        ref={picker}
        type="file"
        multiple
        hidden
        accept={health?.accepts.join(",")}
        onChange={(event) => {
          void upload([...(event.target.files ?? [])]);
          event.target.value = ""; // Lets the same file be picked again.
          setMenu(false);
        }}
      />

      <main className={empty ? "empty" : undefined}>
        <button type="button" className="round menu" onClick={() => setMenu(true)} aria-label="Open chats and files">
          <Icon name="menu" />
        </button>

        <div className="thread" ref={thread}>
          {offline && (
            <p className="banner" role="alert">
              {offline}
            </p>
          )}
          {!offline && health?.search === "failed" && (
            <p className="banner" role="alert">
              The search engine couldn't start, so questions won't work. The server log has the details.
            </p>
          )}
          {!offline && health?.model_problem && <p className="banner">{health.model_problem}</p>}

          {empty ? (
            <div className="welcome">
              <h2>What would you like to know?</h2>
              <p>Paste a PDF or an image, then ask about it. Every answer shows the page it came from.</p>
            </div>
          ) : (
            turns.map((turn, i) => (
              <Answer
                key={turn.id}
                turn={turn}
                showFiles={!sameFiles(turn, turns[i - 1])}
                documents={documents ?? []}
                previews={previews}
                openSource={open}
                onOpen={setOpen}
              />
            ))
          )}
        </div>

        <div className="ask">
          {problems.length > 0 && (
            <div className="problems" role="alert">
              {problems.map((problem, i) => (
                <p key={i}>{problem}</p>
              ))}
              <button type="button" className="quiet" onClick={() => setProblems([])}>
                Dismiss
              </button>
            </div>
          )}
          <Composer
            draft={draft}
            attached={attached}
            uploading={uploading}
            previews={previews}
            readyCount={ready.length}
            busy={busy}
            canSend={canSend && draft.trim() !== ""}
            onDraft={setDraft}
            onSend={() => void ask(draft)}
            onStop={() => running.current?.abort()}
            onAdd={() => picker.current?.click()}
            onDetach={(id) => setSelected((ids) => ids.filter((i) => i !== id))}
          />
          {empty && suggestions.length > 0 && (
            <div className="suggestions">
              {suggestions.map((text) => (
                <button key={text} type="button" disabled={!canSend} onClick={() => void ask(text)}>
                  {text}
                </button>
              ))}
            </div>
          )}
          <p className="fine-print">
            {empty
              ? `You can also drop files anywhere${health ? `, up to ${health.max_upload_mb} MB each` : ""}.`
              : "Each question is answered on its own. Answers can be wrong, so check the page."}
          </p>
        </div>
      </main>

      {open && (
        <section className="page" aria-label="Source page">
          <header>
            <div>
              <h2>{open.document_name}</h2>
              <p>
                Page {open.page}
                {open.from_image && ". This text was read from an image, so check it against the page."}
              </p>
            </div>
            <button type="button" className="round" onClick={() => setOpen(null)} aria-label="Close" title="Close">
              <Icon name="close" />
            </button>
          </header>
          <a href={api.pageImage(open)} target="_blank" rel="noreferrer" title="Open full size">
            <img src={api.pageImage(open)} alt={`Page ${open.page} of ${open.document_name}`} />
          </a>
          <h3>Passage used</h3>
          <blockquote>{open.text}</blockquote>
        </section>
      )}

      {dragging && <div className="drop">Drop to ask about it</div>}
    </div>
  );
}
