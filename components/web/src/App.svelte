<script lang="ts">
  import { Header, Controls, PipelineCard, ActivityFeed, Console } from './lib/components';
  import KitchenDisplay from './lib/components/KitchenDisplay.svelte';
  import { createVoiceSession } from './lib/websocket';

  const voiceSession = createVoiceSession();
  const isKitchen = window.location.pathname.startsWith('/kitchen');
</script>

{#if isKitchen}
  <KitchenDisplay />
{:else}
  <div class="max-w-3xl mx-auto">
    <Header />
    <Controls onStart={() => voiceSession.start()} onStop={() => voiceSession.stop()} />
    <PipelineCard />
    <ActivityFeed />
    <Console />
  </div>
{/if}

