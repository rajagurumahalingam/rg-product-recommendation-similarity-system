import { useEffect, useRef, useState } from 'react'
import { api, categoryHue, categoryIcon, titleCase } from './api.js'

export function CategoryBadge({ main, sub }) {
  const hue = categoryHue(main)
  return (
    <span className="badge" style={{ '--hue': hue }}>
      {categoryIcon(main)} {titleCase(main)}
      {sub && <span className="badge-sub"> · {titleCase(sub)}</span>}
    </span>
  )
}

export function ProductThumb({ main, size = 48 }) {
  const hue = categoryHue(main)
  return (
    <div className="thumb" style={{ '--hue': hue, width: size, height: size, fontSize: size * 0.48 }}>
      {categoryIcon(main)}
    </div>
  )
}

export function Segmented({ value, onChange, options }) {
  return (
    <div className="segmented">
      {options.map((o) => (
        <button key={o.value} className={value === o.value ? 'active' : ''}
          onClick={() => onChange(o.value)} title={o.hint} type="button">
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function ProductSearch({ onPick }) {
  const [q, setQ] = useState('')
  const [items, setItems] = useState([])
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const boxRef = useRef(null)

  useEffect(() => {
    if (q.trim().length < 2) { setItems([]); return }
    const t = setTimeout(() => {
      api.search(q, 8).then((r) => { setItems(r); setActive(0); setOpen(true) }).catch(() => {})
    }, 180)
    return () => clearTimeout(t)
  }, [q])

  useEffect(() => {
    const close = (e) => boxRef.current && !boxRef.current.contains(e.target) && setOpen(false)
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const pick = (p) => { onPick(p); setOpen(false); setQ('') }

  const onKey = (e) => {
    if (!open || !items.length) return
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive((a) => (a + 1) % items.length) }
    if (e.key === 'ArrowUp') { e.preventDefault(); setActive((a) => (a - 1 + items.length) % items.length) }
    if (e.key === 'Enter') { e.preventDefault(); pick(items[active]) }
    if (e.key === 'Escape') setOpen(false)
  }

  return (
    <div className="search" ref={boxRef}>
      <span className="search-icon">⌕</span>
      <input value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={onKey}
        onFocus={() => items.length && setOpen(true)}
        placeholder="Search the catalogue — e.g. “adidas running shoe”, “silk saree”, “air fryer”" />
      {open && (
        <div className="dropdown">
          {items.length === 0 && <div className="dropdown-empty">No products match “{q}”</div>}
          {items.map((p, i) => (
            <button key={p.id} className={`dropdown-item ${i === active ? 'active' : ''}`}
              onMouseEnter={() => setActive(i)} onClick={() => pick(p)} type="button">
              <ProductThumb main={p.main_category} size={34} />
              <div>
                <div className="dropdown-name">{titleCase(p.name)}</div>
                <div className="muted small">{titleCase(p.main_category)} · {titleCase(p.sub_category)} · #{p.id}</div>
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

function WordPopover({ word, onClose }) {
  const [data, setData] = useState(null)
  useEffect(() => {
    api.similarWords(word).then(setData).catch(() => setData([]))
  }, [word])
  return (
    <div className="popover" onClick={(e) => e.stopPropagation()}>
      <div className="popover-head">
        <span>Nearest words to <b>{word}</b></span>
        <button className="icon-btn" onClick={onClose} type="button">✕</button>
      </div>
      {!data && <div className="muted small">Loading…</div>}
      {data && data.length === 0 && <div className="muted small">Not in vocabulary</div>}
      {data && data.map((w) => (
        <div key={w.word} className="nn-row">
          <span>{w.word}</span>
          <span className="nn-bar"><i style={{ width: `${Math.max(0, w.score) * 100}%` }} /></span>
          <span className="mono small">{w.score.toFixed(2)}</span>
        </div>
      ))}
    </div>
  )
}

export function Pipeline({ data }) {
  const [word, setWord] = useState(null)
  const q = data.query
  const counts = q.tokens.reduce((a, t) => ({ ...a, [t.status]: (a[t.status] || 0) + 1 }), {})
  const max = q.vector_preview ? Math.max(...q.vector_preview.map(Math.abs)) : 1
  const methodLabel = { word2vec: 'Word2Vec (mean of word vectors)', tfidf: 'TF-IDF (char 3–5-grams)', hybrid: `Hybrid (${Math.round(data.alpha * 100)}% Word2Vec + ${100 - Math.round(data.alpha * 100)}% TF-IDF)` }[data.method]

  return (
    <div className="card pipeline">
      <h3>How this result was computed</h3>
      <ol className="steps">
        <li>
          <div className="step-title">Raw input</div>
          <div className="code-box">{q.text}</div>
        </li>
        <li>
          <div className="step-title">Cleaning</div>
          <div className="muted small">lowercase · strip punctuation · collapse spaces</div>
          <div className="code-box">{q.cleaned_text}</div>
        </li>
        <li>
          <div className="step-title">Tokens & vocabulary lookup</div>
          <div className="muted small">
            {q.tokens.length} tokens · {counts.known || 0} known · {counts.variant || 0} via variant · {counts.oov || 0} unknown — click a word to see its neighbours
          </div>
          <div className="tokens" onClick={() => setWord(null)}>
            {q.tokens.map((t, i) => (
              <span key={i} className={`token ${t.status}`}
                title={t.status === 'variant' ? `mapped to: ${t.used.join(', ')}` : t.status}
                onClick={(e) => { e.stopPropagation(); t.status !== 'oov' && setWord(t.used[0]) }}>
                {t.token}{t.status === 'variant' && <sup>→{t.used.join('+')}</sup>}
              </span>
            ))}
            {word && <WordPopover word={word} onClose={() => setWord(null)} />}
          </div>
        </li>
        <li>
          <div className="step-title">Embedding</div>
          {q.vector_preview ? (
            <>
              <div className="muted small">mean of {q.vector_dim}-d word vectors → L2-normalised (first 12 dims shown)</div>
              <div className="vec">
                {q.vector_preview.map((v, i) => (
                  <div key={i} className="vec-col" title={v}>
                    <div className={`vec-bar ${v < 0 ? 'neg' : ''}`} style={{ height: `${(Math.abs(v) / max) * 50}%` }} />
                  </div>
                ))}
              </div>
            </>
          ) : <div className="muted small">No known words — dense vector unavailable.</div>}
        </li>
        <li>
          <div className="step-title">Similarity & ranking</div>
          <div className="muted small">{methodLabel} · cosine similarity vs. all products · de-duplicated top-{data.results.length}</div>
          <div className="timing">⚡ {data.elapsed_ms} ms</div>
        </li>
      </ol>
      {data.notes.map((n, i) => <div key={i} className="note">ℹ️ {n}</div>)}
    </div>
  )
}

export function ResultCard({ item, onPivot, showBreakdown }) {
  const pct = Math.max(0, Math.min(1, item.score)) * 100
  return (
    <div className="result" style={{ animationDelay: `${item.rank * 35}ms` }}>
      <div className="rank">{item.rank}</div>
      <ProductThumb main={item.main_category} size={46} />
      <div className="result-body">
        <div className="result-name" title={item.name}>{titleCase(item.name)}</div>
        <CategoryBadge main={item.main_category} sub={item.sub_category} />
        {showBreakdown && (item.w2v_score !== undefined || item.tfidf_score !== undefined) && (
          <div className="breakdown mono small">
            {item.w2v_score !== undefined && <span>w2v {item.w2v_score.toFixed(3)}</span>}
            {item.tfidf_score !== undefined && <span>tf-idf {item.tfidf_score.toFixed(3)}</span>}
          </div>
        )}
      </div>
      <div className="result-side">
        <div className="score mono">{item.score.toFixed(3)}</div>
        <div className="score-bar"><i style={{ width: `${pct}%` }} /></div>
        <button className="ghost-btn" onClick={() => onPivot(item)} type="button">Find similar →</button>
      </div>
    </div>
  )
}
