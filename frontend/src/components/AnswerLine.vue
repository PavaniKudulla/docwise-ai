<script setup>
defineProps({ pieces: { type: Array, required: true }, openNumber: { type: Number, default: 0 } })
defineEmits(['open'])
</script>

<template>
  <template v-for="(piece, i) in pieces" :key="i">
    <button v-if="piece.number" type="button" class="cite" :class="{ open: piece.number === openNumber }"
      :aria-label="`Show source ${piece.number}`" @click="$emit('open', piece.number)">{{ piece.number }}</button>
    <strong v-else-if="piece.bold">{{ piece.text }}</strong>
    <template v-else>{{ piece.text }}</template>
  </template>
</template>

<style scoped>
.cite { border: 0; cursor: pointer; min-width: 26px; height: 26px; margin: 0 2px; padding: 0 7px; border-radius: 6px; font-size: 0.875rem; font-weight: 650; line-height: 26px; vertical-align: 1px; background: #fff; }
.cite:hover, .cite.open { background: var(--marker); }
strong { font-weight: 650; }
</style>
