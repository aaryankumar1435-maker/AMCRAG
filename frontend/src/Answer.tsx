import { useState } from "react";
import { AnswerText, citedNumbers, withoutCitations } from "./AnswerText";
import { pageImage, type AnswerEvent, type Doc, type Source } from "./api";
import { isBusy, statusOf, Thumbnail } from "./files";

export interface Turn {
  id: string;
  question: string;
  /** The files this was asked about. Empty means all of them. */
  files: { id: string; name: string }[];
  text: string;
  state: "reading" | "searching" | "writing" | "finished" | "stopped" | "failed";
  error?: string;
  evidence?: Extract<AnswerEvent, { type: "evidence" }>;
  done?: Extract<AnswerEvent, { type: "done" }>;
}

const VERDICTS = {
  correct: "The passages match the question well.",
  ambiguous: "The passages match only partly, so check the sources.",
  incorrect: "No passage matched well enough to use.",
  overview: "Written from passages spread evenly through the text, so details in between may be missing.",
};

interface Props {
  turn: Turn;
  /** Whether to show the files, which is only useful when they change. */
  showFiles: boolean;
  documents: Doc[];
  previews: Record<string, string>;
  openSource: Source | null;
  onOpen: (source: Source) => void;
}

export function Answer({ turn, showFiles, documents, previews, openSource, onOpen }: Props) {
  const [showAll, setShowAll] = useState(false);
  const [copied, setCopied] = useState(false);
  const sources = turn.evidence?.sources ?? [];
  const cited = citedNumbers(turn.text);
  const citedSources = sources.filter((s) => cited.has(s.number));
  const settled = ["finished", "stopped", "failed"].includes(turn.state);
  const unread = documents.filter((d) => isBusy(d) && turn.files.some((f) => f.id === d.id));
  const shown = showAll || citedSources.length === 0 ? sources : citedSources;
  const hidden = sources.length - shown.length;

  return (
    <article className="turn">
      <div className="asked">
        {showFiles && turn.files.length > 0 && (
          <ul aria-label="Asked about">
            {turn.files.map((file) => (
              <li key={file.id}>
                <Thumbnail
                  name={file.name}
                  preview={previews[file.id]}
                  document={documents.find((d) => d.id === file.id)}
                />
                <span className="name" title={file.name}>
                  {file.name}
                </span>
              </li>
            ))}
          </ul>
        )}
        <h2>{turn.question}</h2>
      </div>

      {turn.state === "reading" && (
        <div className="working">
          {unread.length === 0 && <p>Reading your files</p>}
          {unread.map((document) => (
            <p key={document.id}>
              {document.name}: {statusOf(document)}
            </p>
          ))}
        </div>
      )}
      {turn.state === "searching" && <p className="working">Searching your documents</p>}
      {turn.state === "writing" && !turn.text && <p className="working">Reading {sources.length} {sources.length === 1 ? "passage" : "passages"}</p>}
      {turn.text && <AnswerText text={turn.text} sources={sources} onOpen={onOpen} />}
      {turn.state === "stopped" && <p className="note">Stopped.</p>}
      {turn.error && (
        <p className="note bad" role="alert">
          {turn.error}
        </p>
      )}
      {turn.done?.notice && (
        <p className="note">
          {turn.done.notice}
          {turn.done.mode === "passages" && " Until then, here are the passages that best match your question."}
        </p>
      )}
      {turn.state === "finished" && turn.done?.mode === "written" && citedSources.length === 0 && (
        <p className="note">This answer doesn't cite its sources. Check it against the passages below.</p>
      )}

      {settled && shown.length > 0 && (
        <>
          <ul className="sources" aria-label="Sources">
            {shown.map((source) => (
              <li key={source.number}>
                <button type="button" aria-pressed={openSource === source} onClick={() => onOpen(source)}>
                  <img src={pageImage(source)} alt="" loading="lazy" />
                  <span className="where">
                    <b>{source.number}</b>
                    <span className="name">{source.document_name}</span>
                    <span>
                      Page {source.page}
                      {source.from_image && ", from an image"}
                    </span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
          {hidden > 0 && (
            <button type="button" className="quiet" onClick={() => setShowAll(true)}>
              Show {hidden} more {hidden === 1 ? "passage" : "passages"} that weren't cited
            </button>
          )}
        </>
      )}

      {/* Browsers only allow copying on localhost and over HTTPS. */}
      {settled && turn.text && navigator.clipboard && (
        <button
          type="button"
          className="quiet copy"
          onClick={async () => {
            await navigator.clipboard.writeText(withoutCitations(turn.text));
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
          }}
        >
          {copied ? "Copied" : "Copy answer"}
        </button>
      )}

      {turn.evidence && turn.done && (
        <details>
          <summary>How this was answered</summary>
          <p>{VERDICTS[turn.evidence.verdict]}</p>
          {turn.evidence.searches.length > 0 && (
            <>
              <p>{turn.evidence.searches.length === 1 ? "Searched for:" : "Searched again to find better matches:"}</p>
              <ol>
                {turn.evidence.searches.map((search, i) => (
                  <li key={i}>{search}</li>
                ))}
              </ol>
            </>
          )}
          <p>
            Search took {turn.done.seconds.search}s
            {turn.done.mode === "written" && `, writing took ${turn.done.seconds.writing}s`}.
          </p>
        </details>
      )}
    </article>
  );
}
