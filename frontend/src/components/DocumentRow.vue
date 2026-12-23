<script setup>
defineProps({ document: { type: Object, required: true } })
const selected = defineModel({ type: Array })
</script>

<template>
  <div class="row">
    <v-checkbox v-model="selected" :value="document.id" color="primary" density="compact" hide-details class="box" :disabled="document.status === 'failed'">
      <template #label>
        <span class="name">
          {{ document.name }}
          <span v-if="document.status === 'processing'" class="note" role="status">Reading{{ document.progress ? ` ${document.progress}%` : '…' }}</span>
          <span v-else-if="document.status === 'failed'" class="note failed">{{ document.error }}</span>
        </span>
      </template>
    </v-checkbox>
    <slot />
  </div>
</template>

<style scoped>
.row { display: flex; align-items: center; min-height: 44px; padding: 2px 0; }
.box { min-width: 0; flex: 1; }
.name { color: rgb(var(--v-theme-on-surface)); overflow-wrap: anywhere; line-height: 1.3; font-size: 0.95rem; }
.note { display: block; font-size: 0.85rem; color: var(--muted); }
.failed { color: rgb(var(--v-theme-error)); }
.box :deep(.v-selection-control--disabled) { opacity: 1; }
.box :deep(.v-label) { opacity: 1; }
</style>
