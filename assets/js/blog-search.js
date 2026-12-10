const search = document.querySelector('.blog-search');
const form = search.querySelector('form');
const input = form.elements.q;
const status = search.querySelector('[role="status"]');
const results = search.querySelector('.blog-search-results');
const searchUrl = new URL(window.location.href);
let posts;
let indexFailed = false;
let urlTimer;

input.value = searchUrl.searchParams.get('q') ?? '';

function createResult(post, excerpt, match) {
    const row = document.createElement('li');
    const link = document.createElement('a');
    link.href = post.url;
    link.textContent = post.title;
    row.append(link);

    const snippet = document.createElement('p');
    const start = Math.max(0, (match?.index ?? 0) - 55);
    const end = match ? match.index + match[0].length : 0;
    const limit = end + 125;

    if (start > 0) snippet.append('…');
    if (match) {
        const highlight = document.createElement('mark');
        highlight.textContent = match[0];
        snippet.append(excerpt.slice(start, match.index), highlight);
    }
    snippet.append(excerpt.slice(end, limit));
    if (excerpt.length > limit) snippet.append('…');
    row.append(snippet);
    return row;
}

function renderResults() {
    results.replaceChildren();

    if (indexFailed) {
        status.textContent = 'Search could not load. Reload the page to try again.';
        return;
    }

    const query = input.value.trim().replace(/\s+/g, ' ');
    if (!query) {
        status.textContent = '';
        return;
    }
    if (!posts) {
        status.textContent = 'Loading search…';
        return;
    }

    const literal = query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const pattern = new RegExp(literal, 'iu');
    const titleResults = [];
    const bodyResults = [];

    for (const post of posts) {
        const bodyMatch = pattern.exec(post.body);
        const metadataMatch = bodyMatch ? null : pattern.exec(post.metadata);
        const excerpt = metadataMatch ? post.metadata : post.body;
        const match = bodyMatch ?? metadataMatch;

        if (pattern.test(post.title)) {
            titleResults.push(createResult(post, excerpt, match));
        } else if (match) {
            bodyResults.push(createResult(post, excerpt, match));
        }
    }

    const matches = [...titleResults, ...bodyResults];
    results.append(...matches);
    const count = matches.length;
    status.textContent = count === 0 ? 'No matching posts' : `${count} matching ${count === 1 ? 'post' : 'posts'}`;
}

function updateSearchUrl() {
    const query = input.value.trim();
    if (query) searchUrl.searchParams.set('q', query);
    else searchUrl.searchParams.delete('q');
    history.replaceState(null, '', searchUrl);
}

form.addEventListener('submit', (event) => {
    event.preventDefault();
    clearTimeout(urlTimer);
    updateSearchUrl();
    renderResults();
});
input.addEventListener('input', () => {
    clearTimeout(urlTimer);
    urlTimer = setTimeout(updateSearchUrl, 200);
    renderResults();
});
renderResults();

fetch(search.dataset.index)
    .then((response) => {
        if (!response.ok) throw new Error('Could not load the search index');
        return response.json();
    })
    .then((index) => {
        posts = index;
        renderResults();
    })
    .catch(() => {
        indexFailed = true;
        renderResults();
    });
