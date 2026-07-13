import { NavLink } from 'react-router-dom'
import { Home, Search, Settings } from 'lucide-react'

import { cn } from '@/lib/utils'

type NavItem = {
  to: string
  label: string
  icon: React.ReactNode
}

export function BottomNav({ labels }: { labels: { home: string; search: string; settings: string } }) {
  const items: NavItem[] = [
    { to: '/', label: labels.home, icon: <Home /> },
    { to: '/search', label: labels.search, icon: <Search /> },
    { to: '/settings', label: labels.settings, icon: <Settings /> },
  ]

  return (
    <div className="pointer-events-none fixed bottom-6 left-1/2 z-50 w-[min(420px,calc(100vw-2rem))] -translate-x-1/2 px-2">
      <nav
        className={cn(
          'pointer-events-auto flex items-center justify-between gap-2 rounded-full border border-white/15 bg-white/10 p-2 shadow-lg',
          'backdrop-blur-xl supports-[backdrop-filter]:bg-white/10 dark:border-white/10 dark:bg-white/5',
        )}
      >
        {items.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.to === '/'}
            className={({ isActive }) =>
              cn(
                'group flex flex-1 items-center justify-center gap-2 rounded-full px-3 py-2 text-sm font-medium transition',
                'text-foreground/70 hover:text-foreground',
                isActive && 'bg-background/60 text-foreground shadow-sm ring-1 ring-white/10',
              )
            }
          >
            <span className="opacity-80 [&_svg]:size-4">{item.icon}</span>
            <span className="hidden sm:inline">{item.label}</span>
          </NavLink>
        ))}
      </nav>
    </div>
  )
}

