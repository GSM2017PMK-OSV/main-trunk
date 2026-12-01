#pragma once

namespace cxx
{
    // implements simple  list, it works with no memory allocations
    // but note that it does not owns element nodes

    template<typename TClass> class ;
    template<typename TClass> class ;
    template<typename TClass>
    class  final
    {
    public:
        // declare iterators
        using iterator = <TClass>;

        ()
            : mHead()
            , mTail()
            , mElementCount()
        {
        }
        // disable copy ctor
        (const &) = delete;
        ~()
        {
            clear();
        }

        // disable copy
        & operator = (const &) = delete;

        // insert element node to list
        // @param node: Element node
        inline void insert(<TClass>* node)
        {
            debug_assert(node && !node->mList);
            if (!node || node->mList)
                return;

            node->mNext = nullptr;
            node->mList = this;
            node->mPrev = mTail;
            if (mTail)
            {
                mTail->mNext = node;
            }
            mTail = node;
            if (!mHead)
            {
                mHead = mTail;
            }
            ++mElementCount;
        }

        // remove element node from list
        // @param node: Element node
        inline void remove(<TClass>* node)
        {
            debug_assert(node && node->mList == this);
            if (!node || node->mList != this)
                return;

            if (node == mHead) mHead = node->mNext;
            if (node == mTail) mTail = node->mPrev;
            if (node->mNext)
            {
                node->mNext->mPrev = node->mPrev;
            }
            if (node->mPrev)
            {
                node->mPrev->mNext = node->mNext;
            }
            --mElementCount;
            debug_assert(mElementCount > -1);

            node->set_unlinked();
        }

        // unlink all nodes from list
        inline void clear()
        {
            while (mHead)
            {
                remove(mHead);
            }
        }

        // test whether list has elements
        inline bool has_elements() const { return mHead != nullptr; }

        // test whether list has specified node
        // @param node: Element node
        inline bool contains(<TClass>* node) const
        {
            return node && node->mList == this;
        }

        // get head and tail nodes
        inline <TClass>* get_head_node() const { return mHead; }
        inline <TClass>* get_tail_node() const { return mTail; }

        // get iterator starting node
        inline iterator begin() const { return iterator(mHead); }
        inline iterator cbegin() const { return iterator(mHead); }

        // get iterator ending node
        inline iterator end() const { return iterator(); }
        inline iterator cend() const { return iterator(); }

        // get number of elements in list
        inline  size() const { return mElementCount; }

    private:
        <TClass>* mHead;
        <TClass>* mTail;
         mElementCount;
    };

    // defines  list node
    template<typename TClass>
    class  final
    {
        friend class <TClass>;
        friend class <const TClass>;
        friend class <TClass>;
        friend class <const TClass>;

    public:
        (TClass* element): mElement(element), mNext(), mPrev(), mList()
        {
            debug_assert(element);
        }
        // disable copy ctor
        (const &) = delete;
        ~()
        {
            if (mList)
            {
                mList->remove(this);
            }
        }
        // disable copy
        & operator = (const &) = delete;

        // get sibling nodes
        inline * get_next_node() const { return mNext; }
        inline * get_prev_node() const { return mPrev; }

        // get element 
        inline TClass* get_element() const { return mElement; }

        // remove this node from list
        void unlink()
        {
            debug_assert(mList);
            if (mList)
            {
                mList->remove(this);
            }
        }

        // test whether this node is in list
        bool is_linked() const { return mList != nullptr; }

    private:
        void set_unlinked()
        {
            mNext = nullptr;
            mPrev = nullptr;
            mList = nullptr;
        }

    private:
        TClass* mElement;
        * mNext;
        * mPrev;
        <TClass>* mList;
    };

    // defines  list bidirectional iterator
    template<typename TClass>
    class :
        public std::iterator<std::bidirectional_iterator_tag, TClass*>
    {
    public:
        friend class <typename std::remove_const<TClass>::type>;

        () = default;
        explicit (<TClass>* node)
            : mNode(node)
        {
        }
        // move to next node in list, prefix semantics
        inline & operator ++ ()
        {
            debug_assert(mNode);
            mNode = mNode->get_next_node();
            return *this;
        }

        // move to previous node in list, prefix semantics
        inline & operator -- ()
        {
            debug_assert(mNode);
            mNode = mNode->get_prev_node();
            return *this;
        }

        // move to next node in list, postfix semantics
        inline  operator ++ ()
        {
            debug_assert(mNode);

             it(mNode->get_next_node());
            return it;
        }

        // move to previous node in list, postfix semantics
        inline  operator -- ()
        {
            debug_assert(mNode);

             it(mNode->get_prev_node());
            return it;
        }

        // test whether two iterators  same node or both is nullptr
        bool operator == (const & other) const
        {
            return mNode == other.mNode;
        }

        // test whether two iterators  different nodes
        bool operator != (const & other) const
        {
            return mNode != other.mNode;
        }

        // access to node element 
        inline <TClass>* operator -> () const
        {
            debug_assert(mNode);
            return mNode;
        }

        // access to node element reference
        inline TClass* operator * () const
        {
            debug_assert(mNode);
            return mNode->get_element();
        }

    private:
        <TClass>* mNode = nullptr;
    };

} // namespace cxx