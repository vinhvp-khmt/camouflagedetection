import { useTranslation } from 'react-i18next'

export function SearchPage() {
  const { t } = useTranslation()
  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-28 pt-8">
      <h2 className="text-xl font-semibold tracking-tight">{t('search')}</h2>
      <p className="mt-2 text-sm text-muted-foreground">
        Placeholder screen (add your search feature here).
      </p>
    </div>
  )
}

