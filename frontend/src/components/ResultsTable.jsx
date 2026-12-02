export function RiskBadge({ risk, level }) {
  return <span className={`risk ${level?.toLowerCase()}`}>{risk} · {level}</span>;
}

export default function ResultsTable({ comments, selected, onSelect }) {
  if (!comments.length) return <p className="muted">No comments yet.</p>;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr><th>Risk</th><th>Comment</th><th>Verdict</th><th>Reason</th></tr>
        </thead>
        <tbody>
          {comments.map((c) => (
            <tr key={c._id} className={c.text === selected ? 'sel' : ''} onClick={() => onSelect(c.text)}>
              <td><RiskBadge risk={c.risk} level={c.level} /></td>
              <td className="ctext">{c.text}</td>
              <td>{c.offensive ? <span className="verdict bad">Offensive</span> : <span className="verdict good">OK</span>}</td>
              <td className="muted">{c.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
