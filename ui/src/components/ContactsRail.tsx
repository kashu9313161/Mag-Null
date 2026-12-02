import { memo, useState } from "react";
import { bandLabel, bandShort, classInfo, contactColor, sortContacts, STATE_GLYPH, STATE_TEXT, type SortKey } from "../contactViews";
import type { ContactSnapshot } from "../types";

const COLS: { key: SortKey; label: string }[] = [
  { key: "id", label: "ID" },
  { key: "state", label: "State" },
  { key: "risk", label: "Risk" },          // kept near the left so it shows without scrolling
  { key: "waveform", label: "Waveform" },
  { key: "band", label: "Band" },
  { key: "last", label: "Heard" },
  { key: "bursts", label: "Bursts" },
];

interface Props {
  contacts: ContactSnapshot[];
  nowS: number;
  tuned: boolean;
  selected: string | null;
  onSelect: (id: string) => void;
}

/** Second line of the waveform cell: the class, or "class: not run" with the reason as tooltip. */
function ClassLine({ c }: { c: ContactSnapshot }) {
  const i = classInfo(c);
  return i.label ? (
    <span className="rail-class">{i.label}{i.confidence != null ? ` ${(i.confidence * 100).toFixed(0)}%` : ""}</span>
  ) : (
    <span className="rail-class muted" title={i.why}>class: not run</span>
  );
}

/** Contacts rail: every contact the pipeline is tracking, sortable; clicking a
 *  row selects it and drives every other panel. */
export const ContactsRail = memo(function ContactsRail({ contacts, nowS, tuned, selected, onSelect }: Props) {
  const [key, setKey] = useState<SortKey>("state");
  const [asc, setAsc] = useState(true);
  const rows = sortContacts(contacts, key, asc);
  // One reason for the caption when no contact is classified (it depends only on the source).
  const unclassified = contacts.map(classInfo).filter((i) => i.label == null);
  const why = unclassified.length && unclassified.length === contacts.length ? unclassified[0].why : null;
  const sortBy = (k: SortKey) => {
    if (k === key) setAsc(!asc);
    else {
      setKey(k);
      setAsc(k === "id" || k === "state" || k === "waveform" || k === "band");
    }
  };

  return (
    <div className="rail">
      <h2>Contacts <span className="count">{contacts.length}</span></h2>
      <p className="caption">
        Measured from RF only. Risk: transparent 0–100 score (illustrative weights).
        {why && <> Class {why}.</>}
      </p>
      <table className="rail-table">
        <thead>
          <tr>
            {COLS.map((c) => (
              <th key={c.key} aria-sort={key === c.key ? (asc ? "ascending" : "descending") : "none"}>
                <button onClick={() => sortBy(c.key)}>
                  {c.label}
                  {key === c.key ? (asc ? " ▲" : " ▼") : ""}
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((c) => (
            <tr
              key={c.id}
              className={c.id === selected ? "sel" : ""}
              onClick={() => onSelect(c.id)}
              tabIndex={0}
              onKeyDown={(e) => e.key === "Enter" && onSelect(c.id)}
            >
              <td>
                <i className="chip" style={{ background: contactColor(c.id) }} />
                {c.id}
              </td>
              <td title={c.state}>
                {STATE_GLYPH[c.state]} {STATE_TEXT[c.state] ?? c.state}
              </td>
              <td className="num" title={c.risk ? "risk score 0–100; terms in the inspector" + (c.operator ? `; workflow: ${c.operator.state}` : "") : c.unavailable.risk ?? ""}>
                {c.operator?.allowlisted ? "allow" : c.risk ? c.risk.score.toFixed(0) : "—"}
                {c.operator && c.operator.state !== "NEW" ? ` · ${c.operator.state.slice(0, 3)}` : ""}
              </td>
              <td className="wrap">
                {c.waveform_type.replace("_", " ")}
                <ClassLine c={c} />
              </td>
              <td className="band" title={bandLabel(c.rf.centre_hz, tuned)}>{bandShort(c.rf.centre_hz, tuned)}</td>
              <td title="seconds since last heard">{Math.max(0, nowS - c.last_heard_s).toFixed(2)} s</td>
              <td className="num">{c.n_bursts}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!contacts.length && <p className="empty">No contacts yet.</p>}
    </div>
  );
});
