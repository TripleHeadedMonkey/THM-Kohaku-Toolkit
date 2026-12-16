'use client';

import { useState } from 'react';
import Link from 'next/link';
import axios from 'axios';
import { MainContent, TopBar } from '@/components/layout';
import { apiClient } from '@/utils/api';

type Variants = { condensed: string; tags: string };
const limit = 64 * 1024;
const fieldClass = 'w-full rounded-md border border-gray-600 bg-gray-900 p-3 text-gray-100';
const buttonClass = 'rounded-md bg-slate-600 px-3 py-2 hover:bg-slate-500 disabled:opacity-50';

function saveText(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function CaptionPrep() {
  const [caption, setCaption] = useState('');
  const [result, setResult] = useState<Variants | null>(null);
  const [working, setWorking] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const tooLong = new TextEncoder().encode(caption).byteLength > limit;

  async function prepare(event: React.FormEvent) {
    event.preventDefault();
    if (working || !caption.trim() || tooLong) return;
    setWorking(true);
    setError('');
    setNotice('');
    setResult(null);
    try {
      const { data } = await apiClient.post<Variants>('/api/kohaku/caption-variants', { caption });
      setResult(data);
    } catch (err) {
      const message = axios.isAxiosError(err) ? err.response?.data?.error : undefined;
      setError(typeof message === 'string' ? message : 'Could not prepare caption variants.');
    } finally {
      setWorking(false);
    }
  }

  async function copy(label: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setNotice(label + ' copied.');
    } catch {
      setNotice('Clipboard unavailable. Select the text to copy it, or use Download.');
    }
  }

  return <>
    <TopBar>
      <h1 className="text-2xl font-semibold text-gray-100">Caption prep</h1>
      <Link href="/datasets" className="ml-auto text-sm text-gray-300 underline">Back to Datasets</Link>
    </TopBar>
    <MainContent>
      <div className="mx-auto w-full max-w-5xl space-y-4 p-4">
        <p className="text-gray-300">Paste one structured Prompt Poker caption as labelled text or JSON. The condensed caption keeps subject details in source order. Tags mix short labels with selected brief phrases. The grouped training option uses the same parser. This preview does not read or change dataset files.</p>
        <form onSubmit={prepare} className="space-y-3">
          <label className="block space-y-1">
            <span className="font-semibold text-gray-100">Original caption</span>
            <textarea rows={10} className={fieldClass} value={caption} disabled={working}
              onChange={event => { setCaption(event.target.value); setResult(null); setError(''); setNotice(''); }} />
          </label>
          <button type="submit" className={buttonClass} disabled={working || !caption.trim() || tooLong}>
            {working ? 'Preparing…' : 'Preview variants'}
          </button>
        </form>
        {(error || tooLong) && <p role="alert" className="text-red-300">{error || 'The caption exceeds 64 KiB.'}</p>}
        {result && <div className="grid gap-4 md:grid-cols-2">
          {(['condensed', 'tags'] as const).map(key => {
            const label = key === 'condensed' ? 'Condensed caption' : 'Tags';
            return <section key={key} className="space-y-2">
              <label className="block space-y-1">
                <span className="font-semibold text-gray-100">{label}</span>
                <textarea rows={9} className={fieldClass} readOnly value={result[key]} />
              </label>
              <div className="flex gap-2">
                <button type="button" className={buttonClass} onClick={() => void copy(label, result[key])}>Copy {label.toLowerCase()}</button>
                <button type="button" className={buttonClass} onClick={() => saveText(key + '.txt', result[key])}>Download {key}.txt</button>
              </div>
            </section>;
          })}
        </div>}
        <p role="status" className="text-gray-300">{notice}</p>
      </div>
    </MainContent>
  </>;
}
