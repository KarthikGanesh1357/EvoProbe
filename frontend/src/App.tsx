import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import { DemoPage } from './DemoPage'

const queryClient = new QueryClient({
  defaultOptions: {
    mutations: { retry: false },
  },
})

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <DemoPage />
    </QueryClientProvider>
  )
}
