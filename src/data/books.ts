import type { ImageMetadata } from "astro";
import pachinkoCover from "../assets/books/pachinko-cover.jpg";
import pachinkoReading from "../assets/books/pachinko-reading.jpg";

export interface Book {
  title: string;
  author: string;
  note?: string;
  readYear?: number;
  photos?: { src: ImageMetadata; alt: string }[];
}

// Add books here, most recently read first. Notes and reading years are optional.
export const books: Book[] = [
  {
    title: "Pachinko",
    author: "Min Jin Lee",
    photos: [
      { src: pachinkoCover, alt: "A copy of Pachinko by Min Jin Lee resting on a laptop" },
      { src: pachinkoReading, alt: "Reading Pachinko beside a window overlooking the city" }
    ]
  }
];
