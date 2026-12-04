export interface Book {
  title: string;
  author: string;
  note?: string;
  readYear?: number;
}

// Add books here, most recently read first. Notes and reading years are optional.
export const books: Book[] = [];
