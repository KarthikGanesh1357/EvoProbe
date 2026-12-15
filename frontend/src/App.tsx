import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import { Workspace } from './Workspace'

const queryClient = new QueryClient({
  defaultOptions: {
    mutations: { retry: false },
  },
})

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <Workspace />
    </QueryClientProvider>
  )
}
