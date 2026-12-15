import { useEffect, useId, useState } from 'react';

type Props = {
  label: string;
  values?: string[] | null;
  onCommit: (parts: string[]) => void;
};

export default function TargetNameField({ label, values, onCommit }: Props) {
  const id = useId();
  const source = values?.join(', ') ?? '';
  const [text, setText] = useState(source);
  useEffect(() => setText(source), [source]);
  const commit = () => {
    const parts = text.split(',').map(value => value.trim()).filter(Boolean);
    const normalized = [...new Set(parts)];
    setText(normalized.join(', '));
    onCommit(normalized);
  };
  return <label className="block text-sm font-medium w-full" htmlFor={id}>
    {label}
    <input id={id} className="mt-1 block w-full rounded border border-gray-700 bg-gray-900 px-2 py-1"
      value={text} placeholder="Literal module paths, comma separated"
      onChange={event => setText(event.target.value)} onBlur={commit}
      onKeyDown={event => { if (event.key === 'Enter') { event.preventDefault(); event.currentTarget.blur(); } }} />
  </label>;
}
