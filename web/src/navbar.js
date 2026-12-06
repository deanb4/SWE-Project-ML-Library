// Build navigation bar once and add it to whichever page imports this file.
export function renderNavbar() {
    const nav = document.createElement('nav');
    nav.className = 'navbar';
    
    nav.innerHTML = `
        <a class="brand" href="/">ML Library</a>
        <ul class = "nav-links">
            <li><a href="/showcase.html">Model Demo</a></li>
            <li><a href="/library.html">Library</a></li>
        </ul>
    `;
    document.body.prepend(nav)
}

