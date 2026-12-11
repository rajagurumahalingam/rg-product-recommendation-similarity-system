import { useCallback, useEffect, useState } from 'react'
import { api, titleCase } from './api.js'
import { CategoryBadge, Pipeline, ProductSearch, ProductThumb, ResultCard, Segmented } from './components.jsx'

const METHODS = [
  { value: 'word2vec', label: 'Word2Vec', hint: 'Dense semantic embeddings' },
  { value: 'hybrid', label: 'Hybrid', hint: 'Blend of Word2Vec and TF-IDF' },
  { value: 'tfidf', label: 'TF-IDF', hint: 'Keyword baseline (char n-grams)' },
]

const EXAMPLES = [
  'wireless noise cancelling earbuds with long battery life',
  'cotton kurta for women festive wear',
  'stainless steel pressure cooker 5 litre',
  'kids remote control racing car toy',
  'leather wallet for men brown',
  'smartwach with hart rate moniter', // intentional typos -> OOV handling
]

export default function App() {
  const [stats, setStats] = useState(null)
  const [mode, setMode] = useState('product')
  const [text, setText] = useState('')
  const [method, setMethod] = useState('word2vec')
  const [alpha, setAlpha] = useState(0.7)
  const [topN, setTopN] = useState(12)
  const [sameCat, setSameCat] = useState(false)
  const [query, setQuery] = useState(null) // {product_id} | {text}
  const [result, setResult] = useState(null)
  const [compareOn, setCompareOn] = useState(false)
  const [compare, setCompare] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [trail, setTrail] = useState([])
  const [explore, setExplore] = useState([])

  useEffect(() => {
    api.stats().then(setStats).catch((e) => setError(`Backend not reachable: ${e.message}`))
    api.random(8).then(setExplore).catch(() => {})
  }, [])

  const run = useCallback(async (q) => {
    if (!q) return
    setLoading(true); setError(null)
    const base = { ...q, top_n: topN, alpha, same_category: sameCat }
    try {
      if (compareOn) {
        const all = await Promise.all(METHODS.map((m) => api.recommend({ ...base, method: m.value })))
        setCompare(Object.fromEntries(METHODS.map((m, i) => [m.value, all[i]])))
        setResult(all[0])
      } else {
        setResult(await api.recommend({ ...base, method }))
      }
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [topN, alpha, sameCat, method, compareOn])

  // re-run whenever settings change
  useEffect(() => { run(query) }, [query, run])

  const pickProduct = (p, fromResult = false) => {
    setMode('product')
    setTrail((t) => (fromResult ? [...t, p] : [p]).slice(-6))
    setQuery({ product_id: p.id })
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const submitText = (t = text) => {
    if (!t.trim()) return
    setText(t); setTrail([])
    setQuery({ text: t })
  }

  const surprise = async () => {
    const [p] = await api.random(1)
    pickProduct(p)
  }

  const toggleCompare = () => setCompareOn((c) => !c)

  const qp = result?.query?.product

  return (
    <div className="app">
      <div className="bg-glow" />
      <header className="header">
        <div className="brand">
          <div className="logo">◈</div>
          <div>
            <div className="brand-name">Similarity Studio</div>
            <div className="muted small">Semantic product recommendations</div>
          </div>
        </div>
        {stats && (
          <div className="stats">
            <span className="pill"><b>{stats.products.toLocaleString()}</b> products</span>
            <span className="pill"><b>{stats.categories.length}</b> categories</span>
            <span className="pill"><b>{stats.vocabulary.toLocaleString()}</b> word vocab</span>
            <span className="pill"><b>{stats.vector_dim}-d</b> Word2Vec</span>
          </div>
        )}
      </header>

      <section className="hero card">
        <div className="hero-top">
          <h1>Find products that <span className="grad">mean</span> the same thing.</h1>
          <p className="muted">Pick a catalogue product or describe one in your own words. Products are embedded with Word2Vec and ranked by cosine similarity, so matches depend on meaning rather than exact keywords.</p>
        </div>

        <div className="query-row">
          <Segmented value={mode} onChange={setMode} options={[
            { value: 'product', label: '🗂 Catalogue product' },
            { value: 'text', label: '✍️ Free text' },
          ]} />
        </div>

        {mode === 'product' ? (
          <div className="query-input">
            <ProductSearch onPick={(p) => pickProduct(p)} />
            <button className="btn secondary" onClick={surprise} type="button">🎲 Surprise me</button>
          </div>
        ) : (
          <div className="query-input column">
            <div className="textarea-wrap">
              <textarea value={text} onChange={(e) => setText(e.target.value)} rows={2}
                onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submitText() } }}
                placeholder="Describe a product: title, description, category… (works with unseen words and typos too)" />
              <button className="btn" onClick={() => submitText()} disabled={!text.trim()} type="button">Recommend</button>
            </div>
            <div className="examples">
              {EXAMPLES.map((e) => (
                <button key={e} className="chip" onClick={() => submitText(e)} type="button">{e}</button>
              ))}
            </div>
          </div>
        )}

        <div className="controls">
          <div className="control">
            <label>Representation</label>
            {compareOn ? <div className="muted small compare-note">Comparing all three side by side</div>
              : <Segmented value={method} onChange={setMethod} options={METHODS} />}
          </div>
          {(method === 'hybrid' || compareOn) && (
            <div className="control">
              <label>Word2Vec weight <span className="mono">{alpha.toFixed(2)}</span></label>
              <input type="range" min="0" max="1" step="0.05" value={alpha} onChange={(e) => setAlpha(+e.target.value)} />
            </div>
          )}
          <div className="control">
            <label>Top-N <span className="mono">{topN}</span></label>
            <input type="range" min="3" max="30" value={topN} onChange={(e) => setTopN(+e.target.value)} />
          </div>
          <div className="control toggles">
            <label className={`switch ${query?.product_id === undefined ? 'disabled' : ''}`}>
              <input type="checkbox" checked={sameCat} onChange={(e) => setSameCat(e.target.checked)} />
              <span className="slider" /> Same category only
            </label>
            <label className="switch">
              <input type="checkbox" checked={compareOn} onChange={toggleCompare} />
              <span className="slider" /> Compare methods
            </label>
          </div>
        </div>
      </section>

      {error && <div className="error card">⚠️ {error}</div>}

      {trail.length > 1 && (
        <nav className="trail">
          {trail.map((p, i) => (
            <span key={`${p.id}-${i}`}>
              {i > 0 && <span className="muted"> › </span>}
              <button className="link" onClick={() => { setTrail(trail.slice(0, i + 1)); setQuery({ product_id: p.id }) }} type="button">
                {titleCase(p.name).slice(0, 32)}{p.name.length > 32 ? '…' : ''}
              </button>
            </span>
          ))}
        </nav>
      )}

      {!result && !loading && !error && (
        <section>
          <div className="section-head">
            <h2>Start exploring</h2>
            <button className="ghost-btn" onClick={() => api.random(8).then(setExplore)} type="button">↻ Shuffle</button>
          </div>
          <div className="explore">
            {explore.map((p) => (
              <button key={p.id} className="explore-card card" onClick={() => pickProduct(p)} type="button">
                <ProductThumb main={p.main_category} size={52} />
                <div className="explore-name">{titleCase(p.name)}</div>
                <CategoryBadge main={p.main_category} />
              </button>
            ))}
          </div>
        </section>
      )}

      {result && (
        <section className={`results-layout ${loading ? 'is-loading' : ''}`}>
          <aside className="side">
            <div className="card query-card">
              <div className="eyebrow">Query {qp ? `· product #${qp.id}` : '· free text'}</div>
              {qp ? (
                <div className="query-product">
                  <ProductThumb main={qp.main_category} size={64} />
                  <div>
                    <div className="query-name">{titleCase(qp.name)}</div>
                    <CategoryBadge main={qp.main_category} sub={qp.sub_category} />
                  </div>
                </div>
              ) : <div className="query-name">“{result.query.text}”</div>}
              <div className="known-meter">
                <div className="muted small">Vocabulary coverage {Math.round(result.query.known_ratio * 100)}%</div>
                <div className="score-bar"><i style={{ width: `${result.query.known_ratio * 100}%` }} /></div>
              </div>
            </div>
            <Pipeline data={result} />
          </aside>

          <div className="main">
            {compareOn && compare ? (
              <div className="compare">
                {METHODS.map((m) => (
                  <div key={m.value} className="compare-col">
                    <div className="section-head">
                      <h2>{m.label}</h2>
                      <span className="muted small">{compare[m.value].elapsed_ms} ms</span>
                    </div>
                    {compare[m.value].method !== m.value && <div className="note">Fell back to {compare[m.value].method}</div>}
                    {compare[m.value].results.map((r) => (
                      <div key={r.id} className="mini-result" onClick={() => pickProduct(r, true)}>
                        <span className="rank sm">{r.rank}</span>
                        <span className="mini-name" title={r.name}>{titleCase(r.name)}</span>
                        <span className="mono small">{r.score.toFixed(3)}</span>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            ) : (
              <>
                <div className="section-head">
                  <h2>Top {result.results.length} recommendations</h2>
                  <span className="muted small">ranked by {result.method === 'tfidf' ? 'TF-IDF' : result.method === 'hybrid' ? 'hybrid' : 'cosine'} similarity</span>
                </div>
                <div className="results">
                  {result.results.map((r) => (
                    <ResultCard key={r.id} item={r} onPivot={(p) => pickProduct(p, true)} showBreakdown={result.method === 'hybrid'} />
                  ))}
                  {result.results.length === 0 && <div className="card muted">No results.</div>}
                </div>
              </>
            )}
          </div>
        </section>
      )}

      {loading && <div className="loader"><span /></div>}

      <footer className="footer muted small">
        FastAPI · Gensim Word2Vec · scikit-learn TF-IDF · React — product similarity engine
      </footer>
    </div>
  )
}
