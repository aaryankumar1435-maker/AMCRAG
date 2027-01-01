import type { Doc } from "./api";
import type { Chat } from "./chats";
import { isBusy, statusOf } from "./files";
import { Icon, Logo } from "./icons";

interface Props {
  open: boolean;
  chats: Chat[];
  chatId: string;
  documents: Doc[] | null;
  selected: string[];
  onNewChat: () => void;
  onOpenChat: (chat: Chat) => void;
  onRemoveChat: (chat: Chat) => void;
  onAdd: () => void;
  onToggle: (document: Doc) => void;
  onRemove: (document: Doc) => void;
  onClose: () => void;
}

export function Sidebar(props: Props) {
  const { open, chats, chatId, documents, selected } = props;
  return (
    <>
      {open && <div className="shade" onClick={props.onClose} />}
      <aside className={open ? "sidebar open" : "sidebar"} aria-label="Chats and files">
        <h1>
          <Logo /> AMCRAG
        </h1>
        <button type="button" className="new-chat" onClick={props.onNewChat}>
          <span>
            <Icon name="plus" />
          </span>
          New chat
        </button>

        <section aria-labelledby="files-title">
          <header>
            <h2 id="files-title">Your files</h2>
            <button type="button" className="link" onClick={props.onAdd}>
              Add
            </button>
          </header>
          {documents?.length === 0 && <p className="hint">Files you add are kept here, so you can ask about them again.</p>}
          <ul aria-live="polite">
            {documents?.map((document) => (
              <li key={document.id} className={isBusy(document) ? "busy" : document.status}>
                <button
                  type="button"
                  className="row"
                  aria-pressed={selected.includes(document.id)}
                  onClick={() => props.onToggle(document)}
                  title={`${document.name}\n${document.warning ?? "Click to ask about this file"}`}
                >
                  <span className="name">{document.name}</span>
                  <span className="status">{statusOf(document)}</span>
                  {selected.includes(document.id) && <Icon name="check" />}
                </button>
                {!isBusy(document) && (
                  <button
                    type="button"
                    className="remove"
                    onClick={() => props.onRemove(document)}
                    aria-label={`Delete ${document.name}`}
                    title="Delete"
                  >
                    <Icon name="close" />
                  </button>
                )}
              </li>
            ))}
          </ul>
        </section>

        {chats.length > 0 && (
          <section aria-labelledby="chats-title">
            <header>
              <h2 id="chats-title">Recent chats</h2>
            </header>
            <ul>
              {chats.map((chat) => (
                <li key={chat.id}>
                  <button
                    type="button"
                    className="row"
                    aria-current={chat.id === chatId || undefined}
                    onClick={() => props.onOpenChat(chat)}
                    title={chat.title}
                  >
                    <span className="name">{chat.title}</span>
                  </button>
                  <button
                    type="button"
                    className="remove"
                    onClick={() => props.onRemoveChat(chat)}
                    aria-label={`Delete chat: ${chat.title}`}
                    title="Delete"
                  >
                    <Icon name="close" />
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </aside>
    </>
  );
}
