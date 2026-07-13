import { Outlet } from 'react-router-dom'
import { useTranslation } from 'react-i18next'

import { BottomNav } from '@/components/bottom-nav/BottomNav'

export default function App() {
  const { t } = useTranslation()

  return (
    <div className="min-h-svh">
      <Outlet />
      <BottomNav labels={{ home: t('home'), search: t('search'), settings: t('settings') }} />
    </div>
  )
}
