import { useCallback, useState } from 'react'

const REQUIRED = 10

interface UploadZoneProps {
  onSelect: (files: File[]) => void
  disabled?: boolean
}

export function UploadZone({ onSelect, disabled }: UploadZoneProps) {
  const [files, setFiles] = useState<File[]>([])
  const [dragOver, setDragOver] = useState(false)

  const handleFiles = useCallback(
    (list: FileList | null) => {
      if (!list?.length) return
      const arr = Array.from(list).filter(
        (f) => f.type.startsWith('image/')
      )
      setFiles(arr)
      if (arr.length === REQUIRED) {
        onSelect(arr)
      } else {
        onSelect([])
      }
    },
    [onSelect]
  )

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      setDragOver(false)
      handleFiles(e.dataTransfer.files)
    },
    [handleFiles]
  )

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(true)
  }, [])

  const onDragLeave = useCallback(() => {
    setDragOver(false)
  }, [])

  const onInputChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      handleFiles(e.target.files)
    },
    [handleFiles]
  )

  const isValid = files.length === REQUIRED

  return (
    <section className="upload-zone">
      <div
        className={`drop-area ${dragOver ? 'drag-over' : ''} ${isValid ? 'valid' : ''}`}
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
      >
        <input
          type="file"
          accept="image/jpeg,image/png,image/webp"
          multiple
          onChange={onInputChange}
          disabled={disabled}
          id="file-input"
          aria-label="Select 10 images"
        />
        <label htmlFor="file-input">
          {files.length === 0
            ? `Drop 10 landscape images here or click to browse`
            : files.length === REQUIRED
              ? `✓ ${REQUIRED} images selected — click "Rank images" below`
              : `Selected ${files.length} of ${REQUIRED} images. Add more.`}
        </label>
      </div>
      {files.length > 0 && files.length !== REQUIRED && (
        <p className="hint">Please select exactly {REQUIRED} images (JPEG, PNG, or WebP).</p>
      )}
    </section>
  )
}
