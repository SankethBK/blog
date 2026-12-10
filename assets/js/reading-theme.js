(() => {
    const themes = new Map([
        ['system', 'System'],
        ['light', 'Light'],
        ['ice', 'Ice'],
        ['dark', 'Dark'],
        ['midnight', 'Midnight'],
        ['forest', 'Forest'],
        ['ember', 'Ember'],
    ]);
    const storedKey = 'pref-theme';
    const systemDark = window.matchMedia('(prefers-color-scheme: dark)');
    const root = document.documentElement;
    let preference = 'system';
    let picker;

    function restorePreference() {
        try {
            const saved = localStorage.getItem(storedKey);
            preference = themes.has(saved) ? saved : 'system';
        } catch {
            // The picker still works for the current page if storage is unavailable.
        }
    }

    function applyTheme() {
        const theme = preference === 'system' ? (systemDark.matches ? 'dark' : 'light') : preference;
        const isDark = theme !== 'light' && theme !== 'ice';
        root.classList.toggle('dark', isDark);
        document.body?.classList.toggle('dark', isDark);

        if (theme === 'light' || theme === 'dark') delete root.dataset.readingTheme;
        else root.dataset.readingTheme = theme;

        if (picker) picker.value = preference;
    }

    restorePreference();
    applyTheme();

    document.addEventListener('DOMContentLoaded', () => {
        const headerControls = document.querySelector('.header .logo-switches');
        if (!headerControls) return;

        picker = document.createElement('select');
        picker.className = 'reading-theme-picker';
        picker.setAttribute('aria-label', 'Reading theme');
        for (const [value, label] of themes) picker.add(new Option(label, value));
        picker.addEventListener('change', () => {
            preference = picker.value;
            applyTheme();
            try {
                localStorage.setItem(storedKey, preference);
            } catch {
                // Keep the chosen theme for the current page.
            }
        });
        headerControls.prepend(picker);
        applyTheme();
    });

    systemDark.addEventListener('change', applyTheme);
    window.addEventListener('storage', (event) => {
        if (event.key !== storedKey && event.key !== null) return;
        restorePreference();
        applyTheme();
    });
})();
