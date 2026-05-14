<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import type {
    KitchenOrder,
    KitchenOrderStatus,
    KitchenServerEvent,
  } from "../types";

  const statusConfig: Record<
    KitchenOrderStatus,
    { label: string; badge: string; column: string }
  > = {
    nuevo: {
      label: "Nuevo",
      badge: "bg-cyan-100 text-cyan-800 border-cyan-200",
      column: "border-cyan-300",
    },
    en_preparacion: {
      label: "En preparacion",
      badge: "bg-amber-100 text-amber-900 border-amber-200",
      column: "border-amber-300",
    },
    listo: {
      label: "Listo",
      badge: "bg-emerald-100 text-emerald-800 border-emerald-200",
      column: "border-emerald-300",
    },
  };

  const columns: KitchenOrderStatus[] = ["nuevo", "en_preparacion", "listo"];

  let orders = $state<KitchenOrder[]>([]);
  let connected = $state(false);
  let error = $state("");
  let ws: WebSocket | null = null;

  const orderCounts = $derived({
    nuevo: orders.filter((order) => order.status === "nuevo").length,
    en_preparacion: orders.filter((order) => order.status === "en_preparacion")
      .length,
    listo: orders.filter((order) => order.status === "listo").length,
  });

  function upsertOrder(order: KitchenOrder) {
    const index = orders.findIndex((item) => item.id === order.id);
    if (index === -1) {
      orders = [order, ...orders];
      return;
    }

    orders = orders.map((item) => (item.id === order.id ? order : item));
  }

  function handleMessage(event: KitchenServerEvent) {
    if (event.type === "orders_snapshot") {
      orders = event.orders;
      return;
    }

    if (event.type === "order_created" || event.type === "order_updated") {
      upsertOrder(event.order);
      return;
    }

    if (event.type === "error") {
      error = event.message;
    }
  }

  function updateStatus(orderId: string, status: KitchenOrderStatus) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;

    ws.send(
      JSON.stringify({
        type: "update_order_status",
        orderId,
        status,
      })
    );
  }

  function nextStatus(status: KitchenOrderStatus): KitchenOrderStatus | null {
    if (status === "nuevo") return "en_preparacion";
    if (status === "en_preparacion") return "listo";
    return null;
  }

  function formatTime(value: string) {
    return new Intl.DateTimeFormat("es-GT", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    }).format(new Date(value));
  }

  onMount(() => {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${protocol}//${window.location.host}/kitchen/ws`);

    ws.onopen = () => {
      connected = true;
      error = "";
    };

    ws.onmessage = (message) => {
      handleMessage(JSON.parse(message.data));
    };

    ws.onerror = () => {
      error = "No se pudo conectar con cocina.";
    };

    ws.onclose = () => {
      connected = false;
    };
  });

  onDestroy(() => {
    ws?.close();
  });
</script>

<div class="min-h-screen bg-slate-100 text-slate-950 -m-4 px-4 py-5 sm:-m-8 sm:px-8">
  <main class="mx-auto flex max-w-7xl flex-col gap-5">
    <header class="flex flex-col gap-4 border-b border-slate-300 pb-5 sm:flex-row sm:items-end sm:justify-between">
      <div>
        <a class="mb-3 inline-flex text-sm font-medium text-slate-500 hover:text-slate-900" href="/">
          Volver a pedidos por voz
        </a>
        <h1 class="text-3xl font-black tracking-normal sm:text-5xl">Kitchen Display</h1>
        <p class="mt-2 max-w-2xl text-sm text-slate-600">
          Pedidos confirmados en tiempo real desde la experiencia principal.
        </p>
      </div>

      <div class="flex flex-wrap gap-2 text-sm">
        <span class="rounded-md border px-3 py-2 font-semibold {connected ? 'border-emerald-300 bg-emerald-100 text-emerald-800' : 'border-slate-300 bg-white text-slate-600'}">
          {connected ? "En vivo" : "Desconectado"}
        </span>
        <span class="rounded-md border border-slate-300 bg-white px-3 py-2 font-semibold">
          {orders.length} pedidos
        </span>
      </div>
    </header>

    {#if error}
      <div class="rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-red-800">
        {error}
      </div>
    {/if}

    <section class="grid gap-4 lg:grid-cols-3">
      {#each columns as status}
        <div class="min-h-[28rem] border-t-4 bg-white p-4 shadow-sm {statusConfig[status].column}">
          <div class="mb-4 flex items-center justify-between">
            <h2 class="text-sm font-black uppercase tracking-wider text-slate-700">
              {statusConfig[status].label}
            </h2>
            <span class="rounded-md bg-slate-100 px-2.5 py-1 text-sm font-bold text-slate-700">
              {orderCounts[status]}
            </span>
          </div>

          <div class="flex flex-col gap-3">
            {#each orders.filter((order) => order.status === status) as order (order.id)}
              <article class="rounded-md border border-slate-200 bg-slate-50 p-4">
                <div class="mb-3 flex items-start justify-between gap-3">
                  <div>
                    <div class="text-xl font-black">{order.id}</div>
                    <time class="font-mono text-xs text-slate-500">{formatTime(order.createdAt)}</time>
                  </div>
                  <span class="rounded-md border px-2.5 py-1 text-xs font-bold {statusConfig[order.status].badge}">
                    {statusConfig[order.status].label}
                  </span>
                </div>

                <ul class="mb-4 flex flex-col gap-2">
                  {#each order.items as item}
                    <li class="rounded-md bg-white px-3 py-2 text-sm font-semibold text-slate-800">
                      {item}
                    </li>
                  {/each}
                </ul>

                {#if nextStatus(order.status)}
                  <button
                    class="w-full rounded-md bg-slate-950 px-3 py-2.5 text-sm font-bold text-white transition hover:bg-slate-700"
                    onclick={() => updateStatus(order.id, nextStatus(order.status)!)}
                  >
                    Marcar como {statusConfig[nextStatus(order.status)!].label}
                  </button>
                {:else}
                  <div class="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2.5 text-center text-sm font-bold text-emerald-800">
                    Pedido listo
                  </div>
                {/if}
              </article>
            {:else}
              <div class="rounded-md border border-dashed border-slate-300 px-4 py-10 text-center text-sm font-medium text-slate-400">
                Sin pedidos
              </div>
            {/each}
          </div>
        </div>
      {/each}
    </section>
  </main>
</div>
