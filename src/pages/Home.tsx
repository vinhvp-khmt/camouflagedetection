import { useTranslation } from 'react-i18next'
import { useQuery } from '@tanstack/react-query'

import { Button } from '@/components/ui/button'
import { StyledHeroCard } from '@/components/StyledHeroCard'

function fakeFetchMessage() {
  return new Promise<{ message: string; at: string }>((resolve) => {
    setTimeout(() => {
      resolve({ message: 'Hello from React Query', at: new Date().toISOString() })
    }, 450)
  })
}

export function HomePage() {
  const { t } = useTranslation()

  const query = useQuery({
    queryKey: ['demo-message'],
    queryFn: fakeFetchMessage,
  })

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-28 pt-8">
      <StyledHeroCard>
        <div className="flex items-start justify-between gap-4">
          <div className="text-left">
            <h1 className="text-balance text-2xl font-semibold tracking-tight sm:text-3xl">
              {t('appName')}
            </h1>
            <p className="mt-2 text-sm text-muted-foreground">
              React 19 + React Query + Tailwind + Zustand + Zod + i18n + Shadcn UI
            </p>
          </div>
          <Button variant="secondary" onClick={() => query.refetch()} disabled={query.isFetching}>
            {t('queryButton')}
          </Button>
        </div>

        <div className="mt-6 rounded-xl border bg-background/50 p-4 text-left">
          <div className="text-sm font-medium">{t('queryTitle')}</div>
          <div className="mt-2 text-sm text-muted-foreground">
            {query.isPending && 'Loading...'}
            {query.isError && 'Error'}
            {query.data && (
              <div className="space-y-1">
                <div>{query.data.message}</div>
                <div className="text-xs opacity-70">{query.data.at}</div>
              </div>
            )}
          </div>
        </div>
      </StyledHeroCard>
    </div>
  )
}

