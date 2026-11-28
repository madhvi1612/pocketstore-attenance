// VibeID Progressive Web App Service Worker
// Version: 1.0.1
const CACHE_NAME = 'vibeid-kiosk-cache-v2';

// Only safe, non-sensitive static assets are cached.
// Sensitive data (biometrics, API results, credentials, attendance) MUST NEVER be cached.
const SAFE_STATIC_ASSETS = [
  '/',
  '/manifest.webmanifest',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png',
  '/static/icons/icon-maskable-192.png',
  '/static/icons/icon-maskable-512.png',
  'https://fonts.googleapis.com/css2?family=Outfit:wght@400;700;800&display=swap'
];

// Install Event: Pre-cache basic visual shell
self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      // Use cache.addAll with individual catch so failures of external fonts don't break install
      return Promise.allSettled(
        SAFE_STATIC_ASSETS.map((url) => cache.add(url).catch((err) => console.warn('[PWA SW] Pre-cache skip:', url, err)))
      );
    }).then(() => self.skipWaiting())
  );
});

// Activate Event: Clean up old caches and take immediate control
self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => {
      return Promise.all(
        keys.map((key) => {
          if (key !== CACHE_NAME) {
            console.log('[PWA SW] Removing outdated cache:', key);
            return caches.delete(key);
          }
        })
      );
    }).then(() => self.clients.claim())
  );
});

// Fetch Event: Conservative Network-First & API Bypass Strategy
self.addEventListener('fetch', (event) => {
  const req = event.request;
  const url = new URL(req.url);

  // 1. NEVER intercept or cache non-GET requests (e.g., POST /verify_face, /register_face)
  if (req.method !== 'GET') {
    return;
  }

  // 2. NEVER cache any API, attendance, authentication, or biometric routes
  const sensitivePatterns = [
    '/verify_face',
    '/register_face',
    '/get_reports',
    '/get_range_reports',
    '/update_attendance',
    '/api/',
    '/check_status',
    '/attendance',
    '/download_attendance'
  ];

  const isSensitive = sensitivePatterns.some((pattern) => url.pathname.includes(pattern));
  if (isSensitive) {
    // Pass straight to network without caching
    return;
  }

  // 3. For navigation requests (loading the kiosk page /), use Network-First
  if (req.mode === 'navigate' || url.pathname === '/') {
    event.respondWith(
      fetch(req)
        .then((networkResponse) => {
          if (networkResponse && networkResponse.status === 200) {
            const clone = networkResponse.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
          }
          return networkResponse;
        })
        .catch(() => caches.match(req))
    );
    return;
  }

  // 4. Safe Static Assets: Cache-First with Network Fallback
  event.respondWith(
    caches.match(req).then((cachedResponse) => {
      if (cachedResponse) {
        return cachedResponse;
      }
      return fetch(req).then((networkResponse) => {
        // Cache static fonts or icons dynamically if needed
        if (
          networkResponse &&
          networkResponse.status === 200 &&
          (url.pathname.startsWith('/static/') || url.hostname.includes('fonts.gstatic.com'))
        ) {
          const clone = networkResponse.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
        }
        return networkResponse;
      });
    })
  );
});
