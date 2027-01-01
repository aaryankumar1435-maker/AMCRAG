import { Fragment, type ReactNode } from "react";
import type { Source } from "./api";

// Matches [1], [E1], and [1, 2].
const CITATION = /\[(E?\d+(?:\s*,\s*E?\d+)*)\]/g;

const numbersIn = (group: string) => group.split(",").map((n) => Number(n.replace(/\D/g, "")));

export function citedNumbers(text: string): Set<number> {
  return new Set([...text.matchAll(CITATION)].flatMap((match) => numbersIn(match[1])));
}

/** The answer without its citation numbers, which mean nothing outside this page. */
export const withoutCitations = (text: string) => text.replace(/ *\[E?\d+(?:\s*,\s*E?\d+)*\]/g, "").trim();

interface Props {
  text: string;
  sources: Source[];
  onOpen: (source: Source) => void;
}

/** Shows an answer: paragraphs, lists, bold text, code, and citations that open their source. */
export function AnswerText({ text, sources, onOpen }: Props) {
  const inline = (line: string): ReactNode[] =>
    line.split(/(\*\*[^*]+\*\*|`[^`]+`|\[E?\d+(?:\s*,\s*E?\d+)*\])/g).map((part, i) => {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        return <strong key={i}>{inline(part.slice(2, -2))}</strong>;
      }
      if (/^`[^`]+`$/.test(part)) return <code key={i}>{part.slice(1, -1)}</code>;
      const citation = [...part.matchAll(CITATION)][0];
      if (!citation || citation[0] !== part) return <Fragment key={i}>{part}</Fragment>;
      // A number the model made up has no source, so it isn't shown.
      return numbersIn(citation[1]).map((number) => {
        const source = sources.find((s) => s.number === number);
        return (
          source && (
            <button
              key={`${i}-${number}`}
              type="button"
              className="cite"
              onClick={() => onOpen(source)}
              aria-label={`Source ${number}: ${source.document_name}, page ${source.page}`}
              title={`${source.document_name}, page ${source.page}`}
            >
              {number}
            </button>
          )
        );
      });
    });

  // Keeps a citation on the same line as the words it supports.
  const joined = text.replace(/ +(?=\[E?\d)/g, "\u00a0");
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: ReactNode[] } | null = null;
  const closeList = () => {
    if (!list) return;
    const items = list.items.map((item, i) => <li key={i}>{item}</li>);
    blocks.push(list.ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
    list = null;
  };
  for (const raw of joined.split("\n")) {
    // A citation at the start of a line looks like a list number, so it goes to the end.
    const line = raw.trim().replace(/^((?:\[E?\d+\]\s*)+)(\S.*)$/, (_, cited, rest) => `${rest}\u00a0${cited.trim()}`);
    const item = /^(?:([-*•])|(\d+)[.)])\s+(.*)/.exec(line);
    if (item) {
      const ordered = item[2] !== undefined;
      if (list && list.ordered !== ordered) closeList();
      list ??= { ordered, items: [] };
      list.items.push(inline(item[3]));
    } else if (line) {
      closeList();
      const heading = /^#{1,6}\s+(.*)/.exec(line);
      blocks.push(<p key={blocks.length}>{heading ? <strong>{inline(heading[1])}</strong> : inline(line)}</p>);
    }
  }
  closeList();
  return <div className="answer-text">{blocks}</div>;
}
