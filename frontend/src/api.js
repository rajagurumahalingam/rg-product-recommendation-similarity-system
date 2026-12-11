async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {}
    throw new Error(detail || `Request failed (${res.status})`)
  }
  return res.json()
}

export const api = {
  stats: () => request('/stats'),
  search: (q, limit = 8) => request(`/products/search?q=${encodeURIComponent(q)}&limit=${limit}`),
  random: (n = 8) => request(`/products/random?n=${n}`),
  similarWords: (w) => request(`/words/${encodeURIComponent(w)}/similar?topn=8`),
  recommend: (body) => request('/recommend', { method: 'POST', body: JSON.stringify(body) }),
}

const ICONS = [
  ['shoe', '👟'], ['clothing', '👕'], ['tv', '📺'], ['audio', '🎧'], ['camera', '📷'],
  ['accessor', '💍'], ['appliance', '🔌'], ['kitchen', '🍳'], ['kids', '🧸'], ['toys', '🧸'],
  ['sports', '🏋️'], ['bags', '🎒'], ['beauty', '💄'], ['car', '🚗'], ['industrial', '🛠️'],
  ['grocery', '🛒'], ['pet', '🐾'], ['music', '🎸'], ['stores', '🏬'],
]

export function categoryIcon(cat = '') {
  const hit = ICONS.find(([k]) => cat.includes(k))
  return hit ? hit[1] : '📦'
}

export function categoryHue(cat = '') {
  let h = 0
  for (const c of cat) h = (h * 31 + c.charCodeAt(0)) % 360
  return h
}

export const titleCase = (s = '') =>
  s.replace(/\b\w/g, (c) => c.toUpperCase()).replace(/\bS\b/g, 's').replace(/ s /g, "'s ")
