import React, { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { PYTORCH_FILES } from '../ml/pytorchTemplates';

export function PyTorchSourceView() {
  const [activeIdx, setActiveIdx] = useState<number>(0);
  const [copied, setCopied] = useState<boolean>(false);

  const activeFile = PYTORCH_FILES[activeIdx];
  const lines = activeFile.code.split('\n');

  const handleCopy = async () => {
    await navigator.clipboard.writeText(activeFile.code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    const blob = new Blob([activeFile.code], { type: 'text/x-python;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[280px_1fr] gap-6 items-start">
      <aside className="bg-white border border-slate-200 rounded-lg p-4 space-y-2">
        <div className="px-2 pb-2 border-b border-slate-100">
          <h2 className="text-sm font-semibold text-slate-900">GTSRB PyTorch Pipeline</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            43-class production training modules
          </p>
        </div>

        <div className="space-y-1 pt-1">
          {PYTORCH_FILES.map((file, idx) => (
            <button
              key={file.filename}
              type="button"
              onClick={() => setActiveIdx(idx)}
              className={`w-full text-left px-3 py-2.5 rounded-md transition-colors ${
                activeIdx === idx
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-700 hover:bg-slate-100'
              }`}
            >
              <div className="font-mono text-xs font-medium">{file.filename}</div>
              <div className={`text-[11px] mt-0.5 truncate ${activeIdx === idx ? 'text-slate-300' : 'text-slate-500'}`}>
                {file.title}
              </div>
            </button>
          ))}
        </div>
      </aside>

      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900 font-mono">{activeFile.filename}</h3>
            <p className="text-xs text-slate-500">{activeFile.description}</p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy Code'}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Download .py
            </button>
          </div>
        </div>

        <div className="overflow-x-auto bg-slate-950 text-slate-100 p-4 text-xs font-mono leading-relaxed">
          <table className="w-full border-collapse">
            <tbody>
              {lines.map((line, idx) => (
                <tr key={idx} className="hover:bg-slate-900/70">
                  <td className="select-none pr-4 text-right text-slate-600 w-10 tabular-nums align-top">
                    {idx + 1}
                  </td>
                  <td className="whitespace-pre text-slate-100">{line || ' '}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
