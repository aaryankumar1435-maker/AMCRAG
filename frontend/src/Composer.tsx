import { useEffect, useRef } from "react";
import type { Doc } from "./api";
import { isBusy, statusOf, Thumbnail } from "./files";
import { Icon } from "./icons";

export interface Upload {
  key: string;
  name: string;
  preview?: string;
}

interface Props {
  draft: string;
  attached: Doc[];
  uploading: Upload[];
  previews: Record<string, string>;
  readyCount: number;
  busy: boolean;
  canSend: boolean;
  onDraft: (text: string) => void;
  onSend: () => void;
  onStop: () => void;
  onAdd: () => void;
  onDetach: (id: string) => void;
}

function searching(attached: number, ready: number): string {
  if (attached > 0) return attached === 1 ? "Asking about this file" : `Asking about these ${attached} files`;
  if (ready > 0) return ready === 1 ? "Asking about your 1 file" : `Asking about all ${ready} files`;
  return "PDF, image, Word, or text";
}

export function Composer(props: Props) {
  const { draft, attached, uploading, previews, readyCount, busy, canSend } = props;
  const box = useRef<HTMLTextAreaElement>(null);

  // After a file is added, the next thing to do is type a question.
  const files = attached.length + uploading.length;
  useEffect(() => box.current?.focus(), [files]);

  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        props.onSend();
      }}
    >
      {files > 0 && (
        <ul className="attached" aria-label="Files to ask about" aria-live="polite">
          {attached.map((document) => (
            <li key={document.id} className={isBusy(document) ? "busy" : document.status}>
              <Thumbnail name={document.name} preview={previews[document.id]} document={document} />
              <span className="name" title={document.name}>
                {document.name}
              </span>
              <span className="status" title={document.warning ?? undefined}>
                {statusOf(document)}
              </span>
              <button
                type="button"
                onClick={() => props.onDetach(document.id)}
                aria-label={`Don't ask about ${document.name}`}
                title="Take out of this question"
              >
                <Icon name="close" />
              </button>
            </li>
          ))}
          {uploading.map((upload) => (
            <li key={upload.key} className="busy">
              <Thumbnail name={upload.name} preview={upload.preview} />
              <span className="name">{upload.name}</span>
              <span className="status">Uploading</span>
            </li>
          ))}
        </ul>
      )}
      <textarea
        ref={box}
        value={draft}
        onChange={(event) => props.onDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            props.onSend();
          }
        }}
        placeholder={files > 0 || readyCount > 0 ? "Ask a question" : "Paste a PDF or image here"}
        aria-label="Your question"
        maxLength={2000}
        rows={1}
      />
      <div className="actions">
        <button type="button" className="round" onClick={props.onAdd} aria-label="Add files" title="Add files">
          <Icon name="plus" />
        </button>
        <span className="scope">{searching(attached.length, readyCount)}</span>
        {/* The keys keep React from reusing one button for both: a click on Stop would then
            land on a submit button and send whatever is in the box. */}
        {busy ? (
          <button key="stop" type="button" className="round send" onClick={props.onStop} aria-label="Stop" title="Stop">
            <span className="square" />
          </button>
        ) : (
          <button key="ask" type="submit" className="round send" disabled={!canSend} aria-label="Ask" title="Ask">
            <Icon name="send" />
          </button>
        )}
      </div>
    </form>
  );
}
