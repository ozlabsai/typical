'use client'
import { useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import {
  Buildings,
  Bus,
  Fire,
  Lightning,
  Waves,
  MapPin,
  Plus,
  Minus,
  CornersOut,
} from '@phosphor-icons/react'
import { useLanguage } from './language'
import { IconButton } from './ui/icon-button-clean'
import { extent, mapPoint, type Incident, type Report, type Site } from './stream'
import city from './tel-aviv.webp'
import { labels } from './labels'

export const kinds = {
  fire: Fire,
  water: Waves,
  power: Lightning,
  building: Buildings,
  bus: Bus,
  other: MapPin,
}

export function SymbolIcon({ kind, size = 18 }: { kind: string; size?: number }) {
  const Icon = kinds[kind as keyof typeof kinds] ?? MapPin
  return <Icon size={size} weight="fill" />
}

const bounds = L.latLngBounds([extent.south, extent.west], [extent.north, extent.east])
const center = L.latLng(32.07225, 34.777)

function Marker({
  map,
  site,
  groups,
  active,
  select,
  latest,
}: {
  map: L.Map
  site: Report
  groups: Incident[]
  active?: Incident
  select: (id: string) => void
  latest?: Report
}) {
  const { he, t, count: countLabel } = useLanguage()
  const [target] = useState(() => document.createElement('div'))
  const current = active ?? groups.find((g) => !g.closed) ?? groups[0]
  const count = groups.reduce((total, g) => total + g.reports.length, 0)
  useLayoutEffect(() => {
    L.DomEvent.disableClickPropagation(target)
    const marker = L.marker(site, {
      keyboard: false,
      interactive: false,
      icon: L.divIcon({ html: target, className: 'pin-container', iconSize: [40, 40] }),
    }).addTo(map)
    return () => {
      marker.remove()
    }
  }, [map, target, site.lat, site.lng])
  return createPortal(
    <button
      dir={he ? 'rtl' : 'ltr'}
      className="pin"
      data-kind={current.root.kind}
      data-selected={!!active}
      data-closed={groups.every((g) => g.closed)}
      aria-label={t(site.site) + ', ' + countLabel(count, 'report')}
      onClick={() => select(current.root.id)}
    >
      {latest?.site === site.site && <span key={latest.id} className="ripple" />}
      <span className="pin-core">
        <SymbolIcon kind={current.root.kind} size={21} />
      </span>
      {count > 1 && <b>{count}</b>}
      <span className="pin-label">{t(site.site)}</span>
    </button>,
    target,
  )
}

export function CityMap({
  incidents,
  connection,
  selected,
  latest,
  select,
  place,
  focus,
}: {
  incidents: Incident[]
  connection?: { report: Report; prior: Report }
  selected?: Incident
  latest?: Report
  select: (id: string) => void
  place: (site: Site) => void
  focus: boolean
}) {
  const { t, he } = useLanguage()
  const container = useRef<HTMLDivElement>(null)
  const [map, setMap] = useState<L.Map>()
  const [zoom, setZoom] = useState(0)
  const [sizeKey, setSizeKey] = useState('')
  const locations = new Map<string, Incident[]>()
  for (const group of incidents) {
    const key = group.root.site
    const bucket = locations.get(key) ?? []
    bucket.push(group)
    locations.set(key, bucket)
  }
  function overview(map: L.Map) {
    const area = L.latLngBounds([
      [32.057, 34.755],
      [32.086, 34.802],
    ])
    for (const group of incidents) area.extend(group.root)
    // Reserve space below the southernmost pin for the map credit.
    map.fitBounds(area, {
      paddingTopLeft: [26, 15],
      paddingBottomRight: [26, 37],
      maxZoom: 15,
      animate: false,
    })
  }
  useLayoutEffect(() => {
    const m = L.map(container.current!, {
      zoomControl: false,
      attributionControl: false,
      maxBounds: bounds,
      minZoom: 12,
      maxZoom: 16.5,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      maxBoundsViscosity: 1,
    })
    m.on('zoomend', () => setZoom(m.getZoom()))

    m.setView(center, 14.5)
    L.imageOverlay(city, bounds).addTo(m)
    const observer = new ResizeObserver(() => {
      m.invalidateSize()
      const size = m.getSize()
      const span = m.project(bounds.getSouthEast(), 0).subtract(m.project(bounds.getNorthWest(), 0))
      const min = m.getScaleZoom(Math.max(size.x / span.x, size.y / span.y), 0)
      m.setMinZoom(Math.ceil(min * 4) / 4)
      setSizeKey(size.x + 'x' + size.y)
    })
    observer.observe(container.current!)
    setMap(m)
    return () => {
      observer.disconnect()
      m.remove()
    }
  }, [])
  useLayoutEffect(() => {
    if (!map) return
    const layer = L.layerGroup().addTo(map)
    for (const [lat, lng, en, hebrew, rotation] of labels) {
      const text = document.createElement('span')
      text.textContent = he ? hebrew : en
      text.dir = he ? 'rtl' : 'ltr'
      text.style.transform = 'translate(-50%,-50%) rotate(' + (rotation ?? 0) + 'deg)'
      const icon = L.divIcon({
        className: rotation == null ? 'district' : 'street',
        html: text,
        iconSize: [0, 0],
      })
      L.marker([lat, lng], { pane: 'overlayPane', icon, interactive: false, keyboard: false }).addTo(layer)
    }
    return () => {
      layer.remove()
    }
  }, [map, he])
  useLayoutEffect(() => {
    if (!map) return
    const add = (e: L.LeafletMouseEvent) => {
      if (!bounds.contains(e.latlng)) return
      place(mapPoint(e.latlng.lat, e.latlng.lng))
    }
    map.on('click', add)
    return () => {
      map.off('click', add)
    }
  }, [map, place])
  useLayoutEffect(() => {
    if (!map || !connection) return
    const points = [connection.prior, connection.report]
    const line = L.polyline(points, {
      color: '#275ea6',
      dashArray: '5 7',
      weight: 3,
      interactive: false,
    }).addTo(map)
    const small = map.getSize().y < 300
    if (small) {
      map.fitBounds(line.getBounds(), {
        paddingTopLeft: [45, 36],
        paddingBottomRight: [45, 48],
        maxZoom: 14,
        animate: false,
      })
    } else if (!points.every((p) => map.getBounds().pad(-0.1).contains(p))) overview(map)
    return () => {
      line.remove()
    }
  }, [map, connection?.report.id, sizeKey])
  useLayoutEffect(() => {
    if (!map || !selected || connection) return
    const location = selected.root
    if (focus && map.getZoom() < 13.5) {
      map.setView(location, 14.5, { animate: false })
      return
    }
    // Keep the whole shift in view instead of chasing every pin in a burst.
    if (!focus && locations.size > 1 && !map.getBounds().pad(-0.08).contains(location)) {
      overview(map)
      return
    }
    const point = map.latLngToContainerPoint(location)
    const size = map.getSize()
    if (focus || point.x < 80 || point.x > size.x - 80 || point.y < 35 || point.y > size.y - 56)
      map.panTo(location, {
        duration: 0.27,
        animate: !matchMedia('(prefers-reduced-motion: reduce)').matches,
      })
  }, [map, selected?.root.id, focus, latest?.id, connection?.report.id, sizeKey])
  return (
    <div className="map-area" data-compact={zoom < 14.5} data-dots={zoom < 13.5}>
      <div ref={container} className="absolute inset-0" aria-label={t('Tel Aviv simulation map')} />
      <a className="credit" href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">
        <bdi dir="ltr">© OpenStreetMap contributors</bdi>
      </a>
      {map && (
        <>
          {[...locations].map(([site, groups]) => (
            <Marker
              key={site}
              map={map}
              site={groups[0].root}
              groups={groups}
              active={selected?.root.site === site ? selected : undefined}
              select={select}
              latest={latest}
            />
          ))}
          <div className="surface map-tools flex flex-col gap-1 p-1">
            <IconButton
              label={t('Zoom in')}
              icon={<Plus />}
              disabled={zoom >= map.getMaxZoom()}
              onClick={() => map.zoomIn()}
            />
            <IconButton
              label={t('Zoom out')}
              icon={<Minus />}
              disabled={zoom <= map.getMinZoom()}
              onClick={() => map.zoomOut()}
            />
            <div className="border-t border-zinc-200" />
            <IconButton label={t('City overview')} icon={<CornersOut />} onClick={() => overview(map)} />
          </div>
        </>
      )}
    </div>
  )
}
