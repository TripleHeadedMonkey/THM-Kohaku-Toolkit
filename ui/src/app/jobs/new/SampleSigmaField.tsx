"use client";
import { useEffect, useState } from 'react';

export function parseSampleSigmas(text: string): number[] | undefined {
  const tokens = text.trim().split(/[\\s,]+/).filter(Boolean);
  if (!tokens.length) return undefined;
  if (tokens.some(x => !/^(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:e[-+]?\\d+)?$/i.test(x))) {
    throw new Error('Use numbers separated by commas or spaces.');
  }
  const values = tokens.map(Number);
  if (values.some(x => !Number.isFinite(x) || x < 0 || x > 1000) || values.every(x => x === 0)) {
    throw new Error('Enter positive noise levels in 0–1 or 0–1000.');
  }
  return values;
}

export default function SampleSigmaField({
  label = 'Explicit preview sigmas', value, onChange,
}: { label?: string; value?: number[] | number; onChange: (v: number[] | undefined) => void }) {
  const serialized = (Array.isArray(value) ? value.join(', ') : value?.toString()) ?? '';
  const [text, setText] = useState(serialized);
  const [error, setError] = useState('');
  useEffect(() => { setText(serialized); setError(''); }, [serialized]);
  return <label className="block mt-2">
    <span className="block text-sm">{label}</span>
    <input className="w-full p-2 rounded bg-gray-900 border border-gray-600"
      inputMode="text" aria-invalid={!!error} value={text} placeholder="e.g. 1, .58, .25"
      onChange={event => {
        const raw = event.target.value;
        setText(raw);
        try {
          const parsed = parseSampleSigmas(raw);
          event.target.setCustomValidity('');
          setError('');
          onChange(parsed);
        } catch (e) {
          const message = (e as Error).message;
          event.target.setCustomValidity(message);
          setError(message);
        }
      }} />
    <span className="block text-xs text-gray-400">{error || 'Overrides steps and shift. The final zero is automatic.'}</span>
  </label>;
}
