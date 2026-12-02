// Build navigation bar once and add it to whichever page imports this file.
export function renderNavbar() {
    const nav = document.createElement('nav');
    nav.className = 'navbar';
    
    nav.innerHTML = `
        <a class="brand" href="/">ML Library</a>
        <ul>
            <li><a href="/showcase.html">Model Demo</a></li>
            <li><a href="#">Benchmarks</a></li>
            <li><a href="#">Library</a></li>
            <li><a href="#">About</a></li>
        <ul>
    `;
    document.body.prepend(nav)
}

