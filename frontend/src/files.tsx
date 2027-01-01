import { useState } from "react";
import { firstPage, type Doc } from "./api";

/** Returns the files to upload from a paste, or none if the text should be pasted instead. */
export function pastedFiles(clipboard: DataTransfer | null): File[] {
  const files = [...(clipboard?.files ?? [])];
  // Word and Excel add a picture of the copied text. The person wants the text.
  const isPictureOfText = clipboard?.getData("text/plain").trim() && files.every((f) => f.type.startsWith("image/"));
  return isPictureOfText ? [] : files.map(withUsefulName);
}

/** Browsers call every pasted screenshot "image.png", which makes them impossible to tell apart. */
function withUsefulName(file: File): File {
  if (!/^image\.(png|jpe?g)$/i.test(file.name)) return file;
  const now = new Date();
  // The time comes first because long names are cut off at the end.
  const time = [now.getHours(), now.getMinutes(), now.getSeconds()].map((n) => String(n).padStart(2, "0")).join(".");
  const date = now.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
  return new File([file], `Pasted ${time}, ${date}${file.name.slice(5).toLowerCase()}`, { type: file.type });
}

export const isBusy = (document: Doc) => document.status === "queued" || document.status === "processing";

export function statusOf(document: Doc): string {
  if (document.status === "queued") return "Waiting";
  if (document.status === "processing") return document.progress ?? "Processing";
  if (document.status === "failed") return document.error ?? "Couldn't be processed";
  return document.page_count === 1 ? "1 page" : `${document.page_count} pages`;
}

interface ThumbnailProps {
  name: string;
  /** A picture held by this browser, which can be shown before the server has read the file. */
  preview?: string;
  document?: Doc;
}

export function Thumbnail({ name, preview, document }: ThumbnailProps) {
  const [broken, setBroken] = useState(false);
  const image = preview ?? (document?.status === "ready" ? firstPage(document.id) : undefined);
  return (
    <span className="thumb">
      {image && !broken ? (
        <img src={image} alt="" onError={() => setBroken(true)} />
      ) : (
        (name.split(".").pop() ?? "").slice(0, 4).toUpperCase()
      )}
    </span>
  );
}
